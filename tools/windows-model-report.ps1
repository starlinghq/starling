# Published-package Windows x64 smoke report for issue #78. Downloads the pinned model assets anonymously, then
# runs the README quickstart and three samples from projects outside the checkout. Does not pack repository code.
# Inference uses closed-port proxies as an offline smoke check; this is not network-namespace isolation.
#requires -Version 7.0
param(
    [Parameter(Mandatory = $true)][string]$OutDirectory,
    [ValidatePattern('^\d+\.\d+\.\d+$')][string]$Version = '0.5.0'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
if (-not $IsWindows -or [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
    throw 'Run this report on Windows x64.'
}
$root = Split-Path $PSScriptRoot -Parent
$out = [System.IO.Path]::GetFullPath($OutDirectory)
$work = Join-Path ([System.IO.Path]::GetTempPath()) ('starling-model-report-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $out, $work, (Join-Path $work 'apps') | Out-Null
$report = [ordered]@{
    schema_version = 1
    commit = (git -C $root rev-parse HEAD).Trim()
    package_version = $Version
    os = (Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber)
    cpu = @(Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors)
    architecture = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    started_utc = [datetime]::UtcNow.ToString('o')
    offline_check = 'HTTP/HTTPS/ALL_PROXY point at a closed port; not network isolation'
    quickstart_matches_readme_to_3_decimals = $false
    commands = [System.Collections.Generic.List[object]]::new()
    failures = [System.Collections.Generic.List[string]]::new()
}
$saved = @{}
foreach ($name in 'NUGET_PACKAGES', 'NUGET_FALLBACK_PACKAGES', 'STARLING_MODELS', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
    'STARLING_E5_SNAPSHOT', 'STARLING_GLINER2_SNAPSHOT', 'STARLING_QWEN35_SNAPSHOT') {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name)
    [Environment]::SetEnvironmentVariable($name, $null)
}
$env:NUGET_PACKAGES = Join-Path $work 'packages'
$env:STARLING_MODELS = Join-Path $work 'models'

function Run-Dotnet {
    param([string]$Name, [string[]]$Arguments, [switch]$Offline)
    $proxies = @{}
    try {
        if ($Offline) {
            foreach ($key in 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY') {
                $proxies[$key] = [Environment]::GetEnvironmentVariable($key)
                [Environment]::SetEnvironmentVariable($key, $(if ($key -eq 'NO_PROXY') { $null } else { 'http://127.0.0.1:9' }))
            }
        }
        Write-Host "== $Name : dotnet $($Arguments -join ' ')"
        $lines = @(& dotnet @Arguments 2>&1 | ForEach-Object { "$_" })
        $code = $LASTEXITCODE
        $lines | Set-Content (Join-Path $out "$Name.log") -Encoding utf8
        $lines | Write-Host
        $report.commands.Add([ordered]@{ name = $Name; arguments = $Arguments; offline = [bool]$Offline; exit_code = $code })
        if ($code -ne 0) { throw "$Name failed with exit code $code (see $Name.log)." }
        return , $lines
    }
    finally {
        foreach ($key in $proxies.Keys) { [Environment]::SetEnvironmentVariable($key, $proxies[$key]) }
    }
}

function Build-App {
    param([string]$Name)
    $project = Join-Path $work "apps/$Name/$Name.csproj"
    Run-Dotnet -Name "restore-$Name" -Arguments @('restore', $project, '--configfile', (Join-Path $work 'NuGet.Config'),
        '--force-evaluate', "-p:StarlingsVersion=$Version") | Out-Null
    $assets = Get-Content (Join-Path $work "apps/$Name/obj/project.assets.json") -Raw | ConvertFrom-Json
    $packages = @($assets.libraries.PSObject.Properties)
    if ($packages | Where-Object { $_.Value.type -eq 'project' }) { throw "$Name contains a project reference." }
    foreach ($package in $packages) {
        $parts = $package.Name.Split('/')
        if ($parts[0].StartsWith('Starlings.') -and $parts[0] -ne 'Starlings.Tokenizers' -and $parts[1] -ne $Version) {
            throw "$Name resolved $($package.Name), expected $Version."
        }
    }
    $packages.Name | Sort-Object | Set-Content (Join-Path $out "packages-$Name.txt") -Encoding utf8
    Run-Dotnet -Name "build-$Name" -Arguments @('build', $project, '-c', 'Release', '--no-restore',
        '--disable-build-servers', '-m:2', "-p:StarlingsVersion=$Version") | Out-Null
    Copy-Item (Join-Path $work "apps/$Name/packages.lock.json") (Join-Path $out "packages-$Name.lock.json")
    return Join-Path $work "apps/$Name/bin/Release/net10.0/$Name.dll"
}

try {
    Run-Dotnet -Name 'dotnet-info' -Arguments @('--info') | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $work 'NuGet.Config'), @'
<configuration><packageSources><clear /><add key="nuget.org" value="https://api.nuget.org/v3/index.json" /></packageSources></configuration>
'@)
    $readme = Get-Content (Join-Path $root 'README.md') -Raw -Encoding utf8
    $section = [regex]::Match($readme, '(?s)## Quickstart\r?\n(.*?)(?:\r?\n### |\z)').Groups[1].Value
    $code = [regex]::Match($section, '(?s)```csharp\r?\n(.*?)\r?\n```').Groups[1].Value
    $expected = [regex]::Match($section, '(?s)```text\r?\n(.*?)\r?\n```').Groups[1].Value.Trim() -split '\r?\n'
    if (-not $code -or $expected.Count -ne 3) { throw 'README quickstart code/output blocks were not found.' }
    $quickstart = Join-Path $work 'apps/Quickstart'
    New-Item -ItemType Directory $quickstart | Out-Null
    $code | Set-Content (Join-Path $quickstart 'Program.cs') -Encoding utf8
    @"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net10.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings><RestorePackagesWithLockFile>true</RestorePackagesWithLockFile></PropertyGroup>
  <ItemGroup><PackageReference Include="Starlings.Models.E5.Extensions.AI" Version="[$Version]" /><PackageReference Include="Microsoft.ML.OnnxRuntime" Version="[1.30.0]" /></ItemGroup>
</Project>
"@ | Set-Content (Join-Path $quickstart 'Quickstart.csproj') -Encoding utf8
    Copy-Item (Join-Path $quickstart 'Program.cs') (Join-Path $out 'quickstart.cs')
    $program = Build-App 'Quickstart'
    Run-Dotnet -Name 'quickstart-download-and-run' -Arguments @($program) | Out-Null
    $actual = @(Run-Dotnet -Name 'quickstart-offline' -Arguments @($program) -Offline |
        ForEach-Object { $_ } | Where-Object { $_ -match '^\d+[.,]\d{3}\s+passage:' })
    if ($actual.Count -ne 3) { throw "Expected three quickstart scores, got $($actual.Count)." }
    for ($i = 0; $i -lt 3; $i++) {
        $have = ($actual[$i] -split '\s+')[0].Replace(',', '.')
        $want = ($expected[$i] -split '\s+')[0]
        if ($have -ne $want) { throw "Quickstart score $i differs: $have, README $want." }
    }
    $report.quickstart_matches_readme_to_3_decimals = $true

    foreach ($name in 'E5Search', 'Gliner2Ner', 'QwenChat') {
        try {
            $app = Join-Path $work "apps/$name"
            New-Item -ItemType Directory $app | Out-Null
            Get-ChildItem (Join-Path $root "ai-dotnet/samples/$name") -File |
                Where-Object { $_.Extension -in '.cs', '.csproj' } | Copy-Item -Destination $app
            $project = Join-Path $app "$name.csproj"
            # Copies use the requested published version; no repository project references or build props apply.
            [xml]$xml = Get-Content $project -Raw
            $property = $xml.CreateElement('RestorePackagesWithLockFile')
            $property.InnerText = 'true'
            $null = $xml.SelectSingleNode('/Project/PropertyGroup').AppendChild($property)
            $xml.Save($project)
            $program = Build-App $name
            Run-Dotnet -Name "download-$name" -Arguments @($program, 'download', '--cache', $env:STARLING_MODELS) | Out-Null
            $arguments = switch ($name) {
                'E5Search' { @($program, 'search', '--cache', $env:STARLING_MODELS) }
                'Gliner2Ner' { @($program, 'extract', '--cache', $env:STARLING_MODELS) }
                'QwenChat' { @($program, 'ask', '--cache', $env:STARLING_MODELS, '--max-new', '64', 'What is the capital of France? Answer in one sentence.') }
            }
            Run-Dotnet -Name "offline-$name" -Arguments $arguments -Offline | Out-Null
        }
        catch {
            $report.failures.Add("$name : $($_.Exception)`n$($_.ScriptStackTrace)")
            Write-Host $report.failures[$report.failures.Count - 1]
        }
    }
}
catch {
    $report.failures.Add("$($_.Exception)`n$($_.ScriptStackTrace)")
    Write-Host $report.failures[$report.failures.Count - 1]
}
finally {
    $report['completed_utc'] = [datetime]::UtcNow.ToString('o')
    $report['passed'] = $report.quickstart_matches_readme_to_3_decimals -and $report.failures.Count -eq 0
    $report | ConvertTo-Json -Depth 10 | Set-Content (Join-Path $out 'report.json') -Encoding utf8
    foreach ($name in $saved.Keys) { [Environment]::SetEnvironmentVariable($name, $saved[$name]) }
    Remove-Item $work -Recurse -Force -ErrorAction Continue
}
if (-not $report.passed) { exit 1 }
