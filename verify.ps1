[CmdletBinding()]
param(
    [string]$PythonPath,
    [ValidateRange(1, 86400)][int]$TimeoutSeconds = 1800,
    [ValidateRange(1, 86400)][int]$StressTimeoutSeconds = 1800,
    [ValidateRange(0, 20)][int]$GmshStressRuns = 0
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-Location -LiteralPath $PSScriptRoot

$repoRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$reportDirectory = Join-Path $repoRoot "reports"
$runId = "{0}_{1}" -f ([DateTimeOffset]::Now.ToString("yyyyMMdd_HHmmss_fff")), ([guid]::NewGuid().ToString("N").Substring(0, 8))
$reportPath = Join-Path $reportDirectory "verify_$runId.md"
$logDirectory = Join-Path $reportDirectory "verify_$runId-logs"
$script:ReportLines = [Collections.Generic.List[string]]::new()
$script:ReportWriteFailed = $false
$script:RunWatch = [Diagnostics.Stopwatch]::StartNew()
$script:StartedLocal = [DateTimeOffset]::Now
$script:StartedUtc = [DateTimeOffset]::UtcNow
$savedEnvironment = @{
    QT_QPA_PLATFORM = $env:QT_QPA_PLATFORM
    PYTHONDONTWRITEBYTECODE = $env:PYTHONDONTWRITEBYTECODE
    PYTHONPATH = $env:PYTHONPATH
    PYTHONHOME = $env:PYTHONHOME
    COVERAGE_FILE = $env:COVERAGE_FILE
}

function Save-Report {
    try {
        [IO.File]::WriteAllLines($script:ReportPath, [string[]]$script:ReportLines.ToArray(), [Text.UTF8Encoding]::new($true))
        return $true
    }
    catch {
        $script:ReportWriteFailed = $true
        Write-Host "REPORT WRITE ERROR: $($_.Exception.Message)" -ForegroundColor Red
        return $false
    }
}

function Add-ReportLine {
    param([AllowEmptyString()][string]$Text = "")
    $script:ReportLines.Add($Text)
    [void](Save-Report)
}

function Add-ReportBlock {
    param([AllowEmptyString()][string]$Text = "")
    if ([string]::IsNullOrWhiteSpace($Text)) { Add-ReportLine "    (no output)"; return }
    foreach ($line in ($Text -split "`r?`n")) { Add-ReportLine "    $line" }
}

function ConvertTo-HexExitCode {
    param([Nullable[int]]$ExitCode)
    if ($null -eq $ExitCode) { return "N/A" }
    $unsigned = [BitConverter]::ToUInt32([BitConverter]::GetBytes([int]$ExitCode), 0)
    return ("0x{0:X8}" -f $unsigned)
}

function Invoke-Native {
    param(
        [Parameter(Mandatory)][string]$Executable,
        [Parameter(Mandatory)][string[]]$Arguments,
        [Parameter(Mandatory)][int]$Timeout,
        [Parameter(Mandatory)][string]$LogPath
    )

    $watch = [Diagnostics.Stopwatch]::StartNew()
    $process = $null
    $exitCode = $null
    $timedOut = $false
    $exceptionText = $null
    $outputText = ""
    try {
        $startInfo = [Diagnostics.ProcessStartInfo]::new()
        $startInfo.FileName = $Executable
        $startInfo.WorkingDirectory = $repoRoot
        $startInfo.UseShellExecute = $false
        $startInfo.CreateNoWindow = $true
        $startInfo.RedirectStandardOutput = $true
        $startInfo.RedirectStandardError = $true
        $startInfo.StandardOutputEncoding = [Text.UTF8Encoding]::new($false)
        $startInfo.StandardErrorEncoding = [Text.UTF8Encoding]::new($false)
        foreach ($argument in $Arguments) { $startInfo.ArgumentList.Add([string]$argument) }

        $process = [Diagnostics.Process]::new()
        $process.StartInfo = $startInfo
        [void]$process.Start()
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit([int][Math]::Min([long]::MaxValue, [long]$Timeout * 1000))) {
            $timedOut = $true
            try { $process.Kill($true) } catch { try { $process.Kill() } catch {} }
            $process.WaitForExit()
        }
        $stdoutText = $stdoutTask.GetAwaiter().GetResult()
        $stderrText = $stderrTask.GetAwaiter().GetResult()
        $outputText = ($stdoutText + $stderrText).TrimEnd("`r", "`n")
        if (-not $timedOut) { $exitCode = [int]$process.ExitCode }
    }
    catch {
        $exceptionText = $_.Exception.ToString()
        $outputText = $exceptionText
    }
    finally {
        if ($null -ne $process) { $process.Dispose() }
        $watch.Stop()
    }

    try {
        $parent = Split-Path -Parent $LogPath
        if (-not (Test-Path -LiteralPath $parent -PathType Container)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
        [IO.File]::WriteAllText($LogPath, $outputText, [Text.UTF8Encoding]::new($false))
    }
    catch {
        $script:ReportWriteFailed = $true
        $exceptionText = @($exceptionText, "Unable to write command log '$LogPath': $($_.Exception.Message)") -join "`n"
    }

    $hexCode = ConvertTo-HexExitCode -ExitCode $exitCode
    $nativeCrash = $false
    if ($null -ne $exitCode -and $hexCode -match '^0xC[0-9A-F]{7}$') { $nativeCrash = $true }
    if ($outputText -match '(?i)Windows fatal exception:s*codes+0xC[0-9A-F]{7}') { $nativeCrash = $true }
    $kind = if ($timedOut) { "TIMEOUT" } elseif ($nativeCrash) { "NATIVE_CRASH" } elseif ($null -ne $exceptionText) { "COMMAND_ERROR" } elseif ($exitCode -eq 0) { "PASS" } else { "COMMAND_ERROR" }

    return [pscustomobject]@{
        Kind = $kind
        ExitCode = $exitCode
        ExitCodeHex = $hexCode
        DurationSeconds = [Math]::Round($watch.Elapsed.TotalSeconds, 3)
        Output = $outputText
        LogPath = $LogPath
        Exception = $exceptionText
    }
}

function Get-PytestSummary {
    param([string]$XmlPath, [string]$Output)
    $summary = [ordered]@{ Total = 0; Passed = 0; Failed = 0; Errors = 0; Skipped = 0; CollectionErrors = 0; SkipReasons = @() }
    if (Test-Path -LiteralPath $XmlPath -PathType Leaf) {
        try {
            [xml]$xml = [IO.File]::ReadAllText($XmlPath)
            $cases = @($xml.SelectNodes('//testcase'))
            $summary.Total = $cases.Count
            $reasons = [Collections.Generic.List[string]]::new()
            foreach ($case in $cases) {
                if ($case.failure) { $summary.Failed++ }
                elseif ($case.error) { $summary.Errors++ }
                elseif ($case.skipped) {
                    $summary.Skipped++
                    $reason = [string]$case.skipped.message
                    if ([string]::IsNullOrWhiteSpace($reason)) { $reason = [string]$case.skipped.InnerText }
                    $reasons.Add("$($case.classname)::$($case.name) — $reason")
                }
            }
            $summary.Passed = [Math]::Max(0, $summary.Total - $summary.Failed - $summary.Errors - $summary.Skipped)
            $summary.SkipReasons = $reasons.ToArray()
        }
        catch { $summary.CollectionErrors++ }
    }
    if ($Output -match '(?im)^ERROR collecting\s+') {
        $summary.CollectionErrors = [Math]::Max(1, $summary.CollectionErrors)
    }
    elseif ($Output -match '(?im)^ERROR\s+tests[\\/].+') {
        $summary.CollectionErrors = [Math]::Max(1, $summary.CollectionErrors)
    }
    return [pscustomobject]$summary
}

function Get-PytestClassification {
    param($CommandResult, $Summary)
    if ($CommandResult.Kind -in @("TIMEOUT", "NATIVE_CRASH", "COMMAND_ERROR")) { return $CommandResult.Kind }
    if ($Summary.CollectionErrors -gt 0) { return "COLLECTION_ERROR" }
    if ($Summary.Failed -gt 0 -or $Summary.Errors -gt 0) { return "TEST_FAILURE" }
    if ($CommandResult.ExitCode -ne 0) { return "COMMAND_ERROR" }
    if ($Summary.Total -eq 0) { return "COMMAND_ERROR" }
    if ($Summary.Skipped -gt 0) { return "SKIPPED" }
    return "PASS"
}

function Write-StressReport {
    param([string]$Path, [int]$Index, $Result, $Summary, [string]$Classification, [string]$Started, [string]$Ended)
    $lines = @(
        "# Gmsh stress lượt $Index",
        "",
        "- Run ID: $runId",
        "- Bắt đầu: $Started",
        "- Kết thúc: $Ended",
        "- Thời lượng: $($Result.DurationSeconds) giây",
        "- Trạng thái: $(if ($Classification -eq 'PASS') { 'PASS' } else { 'FAIL' })",
        "- Phân loại: $Classification",
        "- Exit code: $($Result.ExitCode) ($($Result.ExitCodeHex))",
        "- Passed/failed/errors/skipped: $($Summary.Passed)/$($Summary.Failed)/$($Summary.Errors)/$($Summary.Skipped)",
        "- Log: $($Result.LogPath)",
        ""
    )
    if ($Summary.SkipReasons.Count -gt 0) { $lines += "## Skip reasons"; $lines += $Summary.SkipReasons | ForEach-Object { "- $_" }; $lines += "" }
    try { [IO.File]::WriteAllLines($Path, [string[]]$lines, [Text.UTF8Encoding]::new($true)); return $true }
    catch { $script:ReportWriteFailed = $true; Write-Host "STRESS REPORT WRITE ERROR: $($_.Exception.Message)" -ForegroundColor Red; return $false }
}

function Get-GitSummary {
    param([string]$GitExecutable)
    $status = Invoke-Native -Executable $GitExecutable -Arguments @("status", "--short", "--untracked-files=all") -Timeout 30 -LogPath (Join-Path $logDirectory "git-status.log")
    $diff = Invoke-Native -Executable $GitExecutable -Arguments @("diff", "--stat", "HEAD") -Timeout 30 -LogPath (Join-Path $logDirectory "git-diff-stat.log")
    return [pscustomobject]@{ StatusResult = $status; DiffResult = $diff }
}

$overallStatus = "FAIL"
$pythonStatus = "NOT_EXECUTED"
$environmentStatus = "NOT_EXECUTED"
$pipCheckStatus = "NOT_EXECUTED"
$runtimeImportStatus = "NOT_EXECUTED"
$pytestStatus = "NOT_EXECUTED"
$pytestClassification = "NOT_EXECUTED"
$ruffStatus = "NOT_EXECUTED"
$coverageStatus = "NOT_EXECUTED"
$openglImportStatus = "NOT_EXECUTED"
$openglContextStatus = "NOT_EXECUTED"
$stressStatus = if ($GmshStressRuns -eq 0) { "SKIPPED" } else { "NOT_EXECUTED" }
$gitStatus = "NOT_EXECUTED"
$pythonRecord = $null
$pythonExe = $null
$suiteSummary = [pscustomobject]@{ Total = 0; Passed = 0; Failed = 0; Errors = 0; Skipped = 0; CollectionErrors = 0; SkipReasons = @() }
$stressFailures = 0
$coverageSummary = "NOT AVAILABLE"
$pipCheckResult = $null
$gitResults = $null
$fatalException = $null
$exitCode = 1

try {
    if (Test-Path -LiteralPath $reportDirectory -PathType Leaf) { throw "Report path is a file: $reportDirectory" }
    New-Item -ItemType Directory -Path $reportDirectory -Force | Out-Null
    if (Test-Path -LiteralPath $reportPath) { throw "Refusing to overwrite existing report: $reportPath" }
    New-Item -ItemType Directory -Path $logDirectory -ErrorAction Stop | Out-Null
    $script:ReportPath = $reportPath

    $env:QT_QPA_PLATFORM = if ($env:OS -eq "Windows_NT") { "windows" } else { "offscreen" }
    $env:PYTHONDONTWRITEBYTECODE = "1"
    Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
    Remove-Item Env:COVERAGE_FILE -ErrorAction SilentlyContinue

    Add-ReportLine "# CAD acceptance verification"
    Add-ReportLine ""
    Add-ReportLine "- Run ID: $runId"
    Add-ReportLine "- Bắt đầu (local): $($script:StartedLocal.ToString('o'))"
    Add-ReportLine "- Bắt đầu (UTC): $($script:StartedUtc.ToString('o'))"
    Add-ReportLine "- Project: $repoRoot"
    Add-ReportLine "- PowerShell: $($PSVersionTable.PSVersion)"
    Add-ReportLine "- Qt platform: $env:QT_QPA_PLATFORM"
    Add-ReportLine "- Timeouts: regular=${TimeoutSeconds}s; stress=${StressTimeoutSeconds}s"
    Add-ReportLine "- Gmsh stress runs requested: $GmshStressRuns"
    Add-ReportLine "- Logs: $logDirectory"
    Add-ReportLine ""

    $expectedPython = [IO.Path]::GetFullPath((Join-Path $repoRoot ".venv-cad\Scripts\python.exe"))
    $selectedPython = if ([string]::IsNullOrWhiteSpace($PythonPath)) { $expectedPython } else { [IO.Path]::GetFullPath($PythonPath) }
    Add-ReportLine "## Python and environment"
    Add-ReportLine "- Expected interpreter: $expectedPython"
    Add-ReportLine "- Requested interpreter: $selectedPython"
    if ($selectedPython -ne $expectedPython) {
        $pythonStatus = "FAIL"
        $environmentStatus = "FAIL"
        Add-ReportLine "- Python status: FAIL (COMMAND_ERROR: interpreter override is not this project's .venv-cad)"
    }
    elseif (-not (Test-Path -LiteralPath $expectedPython -PathType Leaf)) {
        $pythonStatus = "FAIL"
        $environmentStatus = "FAIL"
        Add-ReportLine "- Python status: FAIL (NOT_EXECUTED: .venv-cad interpreter is missing)"
    }
    else {
        $probeCode = @'
import json, pathlib, site, sys
cfg = pathlib.Path(sys.prefix) / "pyvenv.cfg"
cfg_data = {}
if cfg.exists():
    for line in cfg.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            cfg_data[key.strip().lower()] = value.strip().lower()
site_paths = [str(pathlib.Path(p).resolve()) for p in sys.path if p and "site-packages" in p.lower()]
print(json.dumps({"executable":str(pathlib.Path(sys.executable).resolve()),"prefix":str(pathlib.Path(sys.prefix).resolve()),
"base_prefix":str(pathlib.Path(sys.base_prefix).resolve()),"version":list(sys.version_info[:3]),
"user_site":site.ENABLE_USER_SITE,"venv_cfg_exists":cfg.exists(),"include_system_site_packages":cfg_data.get("include-system-site-packages"),
"site_paths":site_paths,"sys_path":[str(pathlib.Path(p).resolve()) for p in sys.path if p]}))
'@
        $probe = Invoke-Native -Executable $expectedPython -Arguments @("-c", $probeCode) -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "python-environment.log")
        if ($probe.Kind -eq "PASS") {
            try { $pythonRecord = $probe.Output | ConvertFrom-Json } catch { $pythonRecord = $null }
        }
        $pythonStatus = if ($null -eq $pythonRecord) { "FAIL" } else { "PASS" }
        $cfgIsolated = $null -ne $pythonRecord -and [string]$pythonRecord.include_system_site_packages -eq "false"
        $prefixIsolated = $null -ne $pythonRecord -and [IO.Path]::GetFullPath([string]$pythonRecord.prefix) -eq [IO.Path]::GetFullPath((Join-Path $repoRoot ".venv-cad"))
        $baseDistinct = $null -ne $pythonRecord -and [IO.Path]::GetFullPath([string]$pythonRecord.base_prefix) -ne [IO.Path]::GetFullPath([string]$pythonRecord.prefix)
        $versionOk = $null -ne $pythonRecord -and $pythonRecord.version[0] -eq 3 -and $pythonRecord.version[1] -eq 14
        $userSiteOff = $null -ne $pythonRecord -and -not [bool]$pythonRecord.user_site
        $sitePathsIsolated = $true
        if ($null -ne $pythonRecord) {
            foreach ($sitePath in $pythonRecord.site_paths) {
                if (-not ([IO.Path]::GetFullPath([string]$sitePath).StartsWith([IO.Path]::GetFullPath((Join-Path $repoRoot ".venv-cad")) + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase))) { $sitePathsIsolated = $false }
            }
        }
        $environmentStatus = if ($probe.Kind -eq "TIMEOUT") { "FAIL" } elseif ($probe.Kind -eq "NATIVE_CRASH") { "FAIL" } elseif ($probe.Kind -eq "COMMAND_ERROR") { "FAIL" } elseif ($cfgIsolated -and $prefixIsolated -and $baseDistinct -and $versionOk -and $userSiteOff -and $sitePathsIsolated) { "PASS" } else { "FAIL" }
        if ($null -ne $pythonRecord) {
            Add-ReportLine "- Executable: $($pythonRecord.executable)"
            Add-ReportLine "- Version: $($pythonRecord.version -join '.')"
            Add-ReportLine "- sys.prefix: $($pythonRecord.prefix)"
            Add-ReportLine "- sys.base_prefix: $($pythonRecord.base_prefix)"
            Add-ReportLine "- user site disabled: $userSiteOff"
            Add-ReportLine "- venv.cfg exists: $($pythonRecord.venv_cfg_exists); include-system-site-packages=false: $cfgIsolated"
            Add-ReportLine "- site-packages isolated: $sitePathsIsolated"
            Add-ReportLine "- sys.path: $($pythonRecord.sys_path -join '; ')"
        }
        else { Add-ReportLine "- Python probe classification: $($probe.Kind); exit $($probe.ExitCode) ($($probe.ExitCodeHex)); log: $($probe.LogPath)" }
    }
    Add-ReportLine "- Environment status: $environmentStatus"
    Add-ReportLine "- PYTHONPATH/PYTHONHOME removed for child processes: yes"
    Add-ReportLine ""

    if ($pythonStatus -eq "PASS") {
        $packageCode = @'
import importlib.metadata as md, json
names = {"cad":"cad", "gmsh":"gmsh", "numpy":"numpy", "PySide6":"PySide6", "meshio":"meshio", "pytest":"pytest", "ruff":"ruff", "coverage":"coverage", "pip":"pip"}
result = {}
for key, dist in names.items():
    try: result[key] = md.version(dist)
    except md.PackageNotFoundError: result[key] = None
print(json.dumps(result))
'@
        $packages = Invoke-Native -Executable $expectedPython -Arguments @("-c", $packageCode) -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "dependency-versions.log")
        Add-ReportLine "## Dependencies"
        Add-ReportLine "- Version probe: $($packages.Kind) (exit $($packages.ExitCode), $($packages.ExitCodeHex))"
        if ($packages.Kind -eq "PASS") {
            try {
                $packageVersions = $packages.Output | ConvertFrom-Json
                foreach ($name in @("cad", "gmsh", "numpy", "PySide6", "meshio", "pytest", "ruff", "coverage", "pip")) { Add-ReportLine "- $name`: $($packageVersions.$name)" }
            }
            catch { Add-ReportLine "- Could not parse package versions: $($_.Exception.Message)" }
        }
        else { Add-ReportLine "- Log: $($packages.LogPath)" }

        $pipCheckResult = Invoke-Native -Executable $expectedPython -Arguments @("-m", "pip", "check") -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "pip-check.log")
        $pipCheckStatus = if ($pipCheckResult.Kind -eq "PASS") { "PASS" } else { "FAIL" }
        Add-ReportLine "- pip check status: $pipCheckStatus; classification: $($pipCheckResult.Kind); exit $($pipCheckResult.ExitCode) ($($pipCheckResult.ExitCodeHex)); log: $($pipCheckResult.LogPath)"
        Add-ReportBlock $pipCheckResult.Output

        $runtimeCode = @'
import cad, gmsh, meshio, numpy, PySide6
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from cad.gui.opengl_renderer import OpenGLTriangleWidget
assert issubclass(OpenGLTriangleWidget, QOpenGLWidget)
print("RUNTIME_IMPORTS_PASS")
'@
        $runtime = Invoke-Native -Executable $expectedPython -Arguments @("-c", $runtimeCode) -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "runtime-imports.log")
        $runtimeImportStatus = if ($runtime.Kind -eq "PASS" -and $runtime.Output -match "RUNTIME_IMPORTS_PASS") { "PASS" } else { "FAIL" }
        Add-ReportLine "- Runtime/application/renderer import status: $runtimeImportStatus; classification: $($runtime.Kind); exit $($runtime.ExitCode) ($($runtime.ExitCodeHex)); log: $($runtime.LogPath)"
        Add-ReportBlock $runtime.Output
        Add-ReportLine ""
    }

    $canRunSuite = $pythonStatus -eq "PASS" -and $environmentStatus -eq "PASS" -and $runtimeImportStatus -eq "PASS" -and $pipCheckStatus -eq "PASS"
    $pytestXmlPath = Join-Path $logDirectory "pytest-junit.xml"
    $coverageFile = Join-Path $logDirectory ".coverage"
    $coverageEnvPath = $env:COVERAGE_FILE
    if ($canRunSuite -and (Test-Path -LiteralPath (Join-Path $repoRoot ".venv-cad\Lib\site-packages\coverage") -PathType Container)) {
        $env:COVERAGE_FILE = $coverageFile
        $pytestArgs = @("-m", "coverage", "run", "--branch", "--source=src/cad", "-m", "pytest", "tests", "-v", "-p", "no:cacheprovider", "--junitxml", $pytestXmlPath)
        $pytestCommand = "python -m coverage run --branch --source=src/cad -m pytest tests -v -p no:cacheprovider --junitxml <run-log>"
    }
    elseif ($canRunSuite) {
        $pytestArgs = @("-m", "pytest", "tests", "-v", "-p", "no:cacheprovider", "--junitxml", $pytestXmlPath)
        $pytestCommand = "python -m pytest tests -v -p no:cacheprovider --junitxml <run-log>"
    }
    else { $pytestArgs = $null }

    Add-ReportLine "## Pytest and coverage"
    if ($canRunSuite) {
        $pytestStarted = [DateTimeOffset]::Now.ToString("o")
        $pytestResult = Invoke-Native -Executable $expectedPython -Arguments $pytestArgs -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "pytest.log")
        $suiteSummary = Get-PytestSummary -XmlPath $pytestXmlPath -Output $pytestResult.Output
        $pytestClassification = Get-PytestClassification -CommandResult $pytestResult -Summary $suiteSummary
        $pytestStatus = if ($pytestClassification -eq "PASS") { "PASS" } elseif ($pytestClassification -eq "SKIPPED") { "SKIPPED" } else { "FAIL" }
        Add-ReportLine "- Command: $pytestCommand"
        Add-ReportLine "- Status: $pytestStatus; classification: $pytestClassification"
        Add-ReportLine "- Passed: $($suiteSummary.Passed); failed: $($suiteSummary.Failed); errors: $($suiteSummary.Errors); skipped: $($suiteSummary.Skipped); collected: $($suiteSummary.Total); collection errors: $($suiteSummary.CollectionErrors)"
        Add-ReportLine "- Exit code: $($pytestResult.ExitCode) ($($pytestResult.ExitCodeHex)); duration: $($pytestResult.DurationSeconds)s"
        Add-ReportLine "- Started: $pytestStarted; log: $($pytestResult.LogPath)"
        if ($suiteSummary.SkipReasons.Count -gt 0) { Add-ReportLine "- Skip reasons:"; foreach ($reason in $suiteSummary.SkipReasons) { Add-ReportLine "  - $reason" } }
        if ($pytestClassification -ne "PASS" -and $pytestClassification -ne "SKIPPED") { Add-ReportBlock $pytestResult.Output }

        if ($null -ne $env:COVERAGE_FILE) { $env:COVERAGE_FILE = $coverageFile }
        $coverageReportResult = Invoke-Native -Executable $expectedPython -Arguments @("-m", "coverage", "report", "--show-missing", "--include=src/cad/*") -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "coverage-report.log")
        $coverageJsonPath = Join-Path $logDirectory "coverage.json"
        $coverageJsonResult = Invoke-Native -Executable $expectedPython -Arguments @("-m", "coverage", "json", "--include=src/cad/*", "-o", $coverageJsonPath) -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "coverage-json.log")
        $coverageTotalsCode = 'import json,sys; t=json.load(open(sys.argv[1],encoding="utf-8"))["totals"]; print(json.dumps({"covered_lines":t["covered_lines"],"missing_lines":t["missing_lines"],"covered_branches":t["covered_branches"],"missing_branches":t["missing_branches"]}))'
        $coverageTotalsResult = if (Test-Path -LiteralPath $coverageJsonPath -PathType Leaf) { Invoke-Native -Executable $expectedPython -Arguments @("-c", $coverageTotalsCode, $coverageJsonPath) -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "coverage-totals.log") } else { $null }
        if ($coverageReportResult.Kind -eq "PASS" -and $coverageJsonResult.Kind -eq "PASS" -and $null -ne $coverageTotalsResult -and $coverageTotalsResult.Kind -eq "PASS") {
            try {
                $totals = $coverageTotalsResult.Output | ConvertFrom-Json
                $lineBase = [double]$totals.covered_lines + [double]$totals.missing_lines
                $branchBase = [double]$totals.covered_branches + [double]$totals.missing_branches
                $linePercent = if ($lineBase -gt 0) { [Math]::Round(100 * [double]$totals.covered_lines / $lineBase, 2) } else { 0 }
                $branchPercent = if ($branchBase -gt 0) { [Math]::Round(100 * [double]$totals.covered_branches / $branchBase, 2) } else { 0 }
                $coverageSummary = "line $linePercent% ($($totals.covered_lines)/$lineBase); branch $branchPercent% ($($totals.covered_branches)/$branchBase)"
                $coverageStatus = if ($pytestStatus -eq "PASS") { "PASS" } else { "FAIL" }
                Add-ReportLine "- Coverage status: $coverageStatus; $coverageSummary"
                Add-ReportLine "- Module report (log: $($coverageReportResult.LogPath)):"
                Add-ReportBlock $coverageReportResult.Output
            }
            catch { $coverageStatus = "FAIL"; Add-ReportLine "- Coverage parsing failed: $($_.Exception.Message)" }
        }
        else { $coverageStatus = "FAIL"; Add-ReportLine "- Coverage status: FAIL; report/json/totals generation failed; report log: $($coverageReportResult.LogPath); JSON log: $($coverageJsonResult.LogPath); totals log: $(if ($coverageTotalsResult) { $coverageTotalsResult.LogPath } else { 'NOT CREATED' })" }
        if ($null -ne $coverageEnvPath) { $env:COVERAGE_FILE = $coverageEnvPath } else { Remove-Item Env:COVERAGE_FILE -ErrorAction SilentlyContinue }
    }
    else {
        $pytestStatus = "NOT_EXECUTED"
        $pytestClassification = "NOT_EXECUTED"
        $coverageStatus = "NOT_EXECUTED"
        Add-ReportLine "- Pytest: NOT_EXECUTED; environment/import/pip checks did not pass."
        Add-ReportLine "- Coverage: NOT_EXECUTED."
    }
    Add-ReportLine ""

    Add-ReportLine "## Ruff"
    if ($canRunSuite) {
        $ruffResult = Invoke-Native -Executable $expectedPython -Arguments @("-m", "ruff", "check", "src", "tests", "--output-format", "concise", "--no-cache") -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "ruff.log")
        $ruffStatus = if ($ruffResult.Kind -eq "PASS") { "PASS" } else { "FAIL" }
        Add-ReportLine "- Status: $ruffStatus; classification: $($ruffResult.Kind); exit: $($ruffResult.ExitCode) ($($ruffResult.ExitCodeHex)); duration: $($ruffResult.DurationSeconds)s; log: $($ruffResult.LogPath)"
        Add-ReportBlock $ruffResult.Output
    }
    else { $ruffStatus = "NOT_EXECUTED"; Add-ReportLine "- Status: NOT_EXECUTED; isolated Python environment checks failed." }
    Add-ReportLine ""

    Add-ReportLine "## Windows OpenGL acceptance"
    if ($env:OS -ne "Windows_NT") {
        $openglImportStatus = "SKIPPED"
        $openglContextStatus = "SKIPPED"
        Add-ReportLine "- Renderer import: SKIPPED (Windows acceptance requires Windows)."
        Add-ReportLine "- Context/framebuffer: SKIPPED (not a Windows host); this prevents overall PASS."
    }
    elseif ($pythonStatus -eq "PASS" -and $environmentStatus -eq "PASS") {
        $importCode = 'from PySide6.QtOpenGLWidgets import QOpenGLWidget; from cad.gui.opengl_renderer import OpenGLTriangleWidget; assert issubclass(OpenGLTriangleWidget,QOpenGLWidget); print("OPENGL_IMPORT_PASS")'
        $importResult = Invoke-Native -Executable $expectedPython -Arguments @("-c", $importCode) -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "opengl-import.log")
        $openglImportStatus = if ($importResult.Kind -eq "PASS" -and $importResult.Output -match "OPENGL_IMPORT_PASS") { "PASS" } else { "FAIL" }
        Add-ReportLine "- Renderer import: $openglImportStatus; classification: $($importResult.Kind); exit: $($importResult.ExitCode) ($($importResult.ExitCodeHex)); log: $($importResult.LogPath)"

        $contextCode = @'
import json, os, sys, time
os.environ["QT_QPA_PLATFORM"] = "windows"
import numpy as np
from PySide6.QtWidgets import QApplication
from cad.gui.opengl_geometry import PreparedRenderScene
from cad.gui.opengl_renderer import OpenGLTriangleWidget
app = QApplication.instance() or QApplication([])
widget = OpenGLTriangleWidget()
widget.resize(360, 280)
widget.set_prepared_scene(PreparedRenderScene.from_arrays(np.array([[-.8,-.7,0],[.8,-.7,0],[0,.8,0]], dtype=float), np.array([[0,1,2]], dtype=np.int64)))
widget.show()
deadline = time.monotonic() + 8
while time.monotonic() < deadline and not widget.resources_initialized and widget.error_message is None:
    app.processEvents(); time.sleep(.02)
result = {"platform":app.platformName(),"initialized":widget.resources_initialized,"framebuffer_changed":False,"error":widget.error_message}
if app.platformName().lower() != "windows": result["status"] = "FAIL"
elif not widget.resources_initialized: result["status"] = "FAIL"
else:
    image = widget.grabFramebuffer(); bg = (14,18,23,255)
    result["framebuffer_changed"] = any(image.pixelColor(x,y).getRgb() != bg for y in range(2,image.height(),4) for x in range(2,image.width(),4))
    result["status"] = "PASS" if result["framebuffer_changed"] else "FAIL"
widget.close(); app.processEvents()
print("OPENGL_CONTEXT_RESULT=" + json.dumps(result))
sys.exit(0 if result["status"] == "PASS" else 3)
'@
        $contextResult = Invoke-Native -Executable $expectedPython -Arguments @("-c", $contextCode) -Timeout $TimeoutSeconds -LogPath (Join-Path $logDirectory "opengl-context.log")
        $contextMatch = [regex]::Match($contextResult.Output, '(?m)^OPENGL_CONTEXT_RESULT=(.+)$')
        if ($contextResult.Kind -eq "PASS" -and $contextMatch.Success) {
            try { $contextData = $contextMatch.Groups[1].Value | ConvertFrom-Json; $openglContextStatus = if ($contextData.status -eq "PASS" -and $contextData.platform -eq "windows" -and $contextData.framebuffer_changed) { "PASS" } else { "FAIL" }; Add-ReportLine "- Qt backend: $($contextData.platform); context initialized: $($contextData.initialized); framebuffer changed: $($contextData.framebuffer_changed); detail: $($contextData.error)" }
            catch { $openglContextStatus = "FAIL"; Add-ReportLine "- Could not parse context result: $($_.Exception.Message)" }
        }
        else { $openglContextStatus = "FAIL"; Add-ReportLine "- Context: $($contextResult.Kind); exit: $($contextResult.ExitCode) ($($contextResult.ExitCodeHex)); log: $($contextResult.LogPath)"; Add-ReportBlock $contextResult.Output }
        Add-ReportLine "- Context/framebuffer status: $openglContextStatus"
    }
    else {
        $openglImportStatus = "NOT_EXECUTED"
        $openglContextStatus = "NOT_EXECUTED"
        Add-ReportLine "- Renderer import and context/framebuffer: NOT_EXECUTED; environment checks failed."
    }
    Add-ReportLine ""

    Add-ReportLine "## Optional Gmsh stress test"
    if ($GmshStressRuns -eq 0) {
        $stressStatus = "SKIPPED"
        Add-ReportLine "- Status: SKIPPED by configuration (GmshStressRuns=0)."
    }
    elseif (-not $canRunSuite) {
        $stressStatus = "NOT_EXECUTED"
        $stressFailures = $GmshStressRuns
        Add-ReportLine "- Status: NOT_EXECUTED; prerequisites failed, so this requested step fails acceptance."
    }
    else {
        $stressStatus = "PASS"
        for ($index = 1; $index -le $GmshStressRuns; $index++) {
            $stressStarted = [DateTimeOffset]::Now.ToString("o")
            $stressXml = Join-Path $logDirectory ("stress-{0:D2}-junit.xml" -f $index)
            $stressLog = Join-Path $logDirectory ("stress-{0:D2}.log" -f $index)
            $stressReport = Join-Path $reportDirectory ("verify_{0}_stress_{1:D2}.md" -f $runId, $index)
            $stressArgs = @("-m", "pytest", "tests", "-v", "-p", "no:cacheprovider", "--junitxml", $stressXml)
            $stressResult = Invoke-Native -Executable $expectedPython -Arguments $stressArgs -Timeout $StressTimeoutSeconds -LogPath $stressLog
            $stressSummary = Get-PytestSummary -XmlPath $stressXml -Output $stressResult.Output
            $classification = Get-PytestClassification -CommandResult $stressResult -Summary $stressSummary
            $stressEnded = [DateTimeOffset]::Now.ToString("o")
            if ($classification -ne "PASS") { $stressFailures++; $stressStatus = "FAIL" }
            $stressReportOk = Write-StressReport -Path $stressReport -Index $index -Result $stressResult -Summary $stressSummary -Classification $classification -Started $stressStarted -Ended $stressEnded
            if (-not $stressReportOk) { $stressFailures++; $stressStatus = "FAIL" }
            Add-ReportLine "- Lượt $index/${GmshStressRuns}: classification=$classification; exit=$($stressResult.ExitCode) ($($stressResult.ExitCodeHex)); duration=$($stressResult.DurationSeconds)s; sequential index=$index; report=$stressReport; log=$stressLog; passed/failed/errors/skipped=$($stressSummary.Passed)/$($stressSummary.Failed)/$($stressSummary.Errors)/$($stressSummary.Skipped)"
            foreach ($reason in $stressSummary.SkipReasons) { Add-ReportLine "  - Skip: $reason" }
        }
        if ($stressFailures -gt 0) { $stressStatus = "FAIL" }
        Add-ReportLine "- Overall stress status: $stressStatus; failed iterations: $stressFailures. Runs were awaited sequentially; no retries were performed."
    }
    Add-ReportLine ""

    Add-ReportLine "## Git status and diff"
    $gitCommand = Get-Command git -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $gitCommand) {
        $gitResults = Get-GitSummary -GitExecutable $gitCommand.Source
        $gitStatus = if ($gitResults.StatusResult.Kind -eq "PASS" -and $gitResults.DiffResult.Kind -eq "PASS") { "PASS" } else { "FAIL" }
        Add-ReportLine "- Status: $gitStatus; dirty state is informational and preserved."
        Add-ReportLine "- git status log: $($gitResults.StatusResult.LogPath)"
        Add-ReportBlock $gitResults.StatusResult.Output
        Add-ReportLine "- git diff --stat HEAD log: $($gitResults.DiffResult.LogPath)"
        Add-ReportBlock $gitResults.DiffResult.Output
    }
    else { $gitStatus = "FAIL"; Add-ReportLine "- Status: FAIL (git executable unavailable)." }

    $requiredStatuses = @($pythonStatus, $environmentStatus, $pipCheckStatus, $runtimeImportStatus, $pytestStatus, $ruffStatus, $coverageStatus, $openglImportStatus, $openglContextStatus, $gitStatus)
    if ($GmshStressRuns -gt 0) { $requiredStatuses += $stressStatus }
    $overallStatus = if (@($requiredStatuses | Where-Object { $_ -ne "PASS" }).Count -eq 0) { "PASS" } else { "FAIL" }
}
catch {
    $fatalException = $_.Exception.ToString()
    $overallStatus = "FAIL"
    try { Add-ReportLine "## Verifier internal error"; Add-ReportBlock $fatalException } catch { $script:ReportWriteFailed = $true }
}
finally {
    $script:RunWatch.Stop()
    $endedLocal = [DateTimeOffset]::Now
    $endedUtc = [DateTimeOffset]::UtcNow
    if ($null -eq $script:ReportPath) { $script:ReportPath = $reportPath }
    try {
        Add-ReportLine ""
        Add-ReportLine "## Final summary"
        Add-ReportLine "- Thời gian kết thúc (local): $($endedLocal.ToString('o'))"
        Add-ReportLine "- Thời gian kết thúc (UTC): $($endedUtc.ToString('o'))"
        Add-ReportLine "- Tổng thời lượng: $([Math]::Round($script:RunWatch.Elapsed.TotalSeconds, 3)) giây"
        Add-ReportLine "- Python: $pythonStatus; environment: $environmentStatus; pip check: $pipCheckStatus"
        Add-ReportLine "- Runtime imports: $runtimeImportStatus; pytest: $pytestStatus ($pytestClassification); Ruff: $ruffStatus; coverage: $coverageStatus"
        Add-ReportLine "- OpenGL import: $openglImportStatus; OpenGL context/framebuffer: $openglContextStatus"
        Add-ReportLine "- Gmsh stress: $stressStatus; requested runs: $GmshStressRuns; failed runs: $stressFailures"
        Add-ReportLine "- Git: $gitStatus"
        if ($fatalException) { Add-ReportLine "- Internal exception: $fatalException" }
        if ($script:ReportWriteFailed) { $overallStatus = "FAIL" }
        Add-ReportLine "- Overall: $overallStatus"
        Add-ReportLine "- Report: $reportPath"
        [void](Save-Report)
    }
    catch {
        $script:ReportWriteFailed = $true
        $overallStatus = "FAIL"
        Write-Host "FINAL REPORT ERROR: $($_.Exception.Message)" -ForegroundColor Red
    }
    foreach ($name in $savedEnvironment.Keys) {
        $value = $savedEnvironment[$name]
        if ($null -eq $value) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue } else { Set-Item "Env:$name" $value }
    }
    if ($script:ReportWriteFailed) { $overallStatus = "FAIL" }
}

if ($overallStatus -eq "PASS" -and -not $script:ReportWriteFailed) { $exitCode = 0 } else { $exitCode = 1 }
Write-Host "`nOverall: $overallStatus" -ForegroundColor $(if ($overallStatus -eq "PASS") { "Green" } else { "Red" })
Write-Host "Pytest: $pytestStatus/$pytestClassification | Ruff: $ruffStatus | Coverage: $coverageStatus | OpenGL: $openglContextStatus | Stress: $stressStatus"
Write-Host "Report: $reportPath"
exit $exitCode
