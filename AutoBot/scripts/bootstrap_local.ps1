<#
.SYNOPSIS
    다른 PC에서 AutoBot 로컬 실행 환경(real_trading_bot + open-trading-api + venv + runtime)을
    초기 설치하거나 GitHub 기준으로 안전하게 동기화/업데이트합니다.
.DESCRIPTION
    - Python 3.12+ 및 git 확인
    - <Root>\runtime\{config,data,log} 생성 (host_role.json 없으면 standby로 초기화)
    - real_trading_bot 및 open-trading-api clone / pull --ff-only (미커밋 변경 시 pull 건너뜀)
    - <Root>\venv 생성 및 AutoBot\requirements.txt SHA-256 비교 후 필요 시 pip install
    - KIS 설정 파일(%USERPROFILE%\KIS\config\kis_devlp.yaml) 점검
.NOTES
    GitHub Private 저장소 HTTPS 인증 시 -GitHubToken 또는 $env:AUTOBOT_GITHUB_TOKEN 을 사용하세요.
    토큰은 디스크(.git/config 등)에 저장되지 않고 해당 git 프로세스 헤더에만 일시 전달됩니다.
#>
[CmdletBinding()]
param(
    [string]$Root = "D:\Trading",
    [string]$RepoUrl = "https://github.com/mmgsdimcfg/real_trading_bot.git",
    [string]$KisRepoUrl = "https://github.com/koreainvestment/open-trading-api.git",
    [string]$Branch = "main",
    [string]$PythonCmd = "",
    [string]$GitHubToken = "",
    [switch]$SkipPip
)

$ErrorActionPreference = "Stop"

function Resolve-Python312 {
    param([string]$Requested)
    $candidates = @()
    if ($Requested.Trim()) {
        $candidates += , @($Requested.Trim())
    }
    $candidates += , @("py", "-3.12")
    $candidates += , @("python")

    foreach ($cand in $candidates) {
        $exe = $cand[0]
        $prefixArgs = @()
        if ($cand.Count -gt 1) { $prefixArgs = $cand[1..($cand.Count - 1)] }
        try {
            $out = & $exe @prefixArgs -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) {
                $parts = $out.Trim().Split('.')
                if ([int]$parts[0] -gt 3 -or ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 12)) {
                    return @{ Exe = $exe; Args = $prefixArgs; Version = $out.Trim() }
                }
            }
        } catch {
            continue
        }
    }
    throw "Python 3.12 이상을 찾을 수 없습니다. (winget install Python.Python.3.12)"
}

function Get-AuthArgs {
    param([string]$Url, [string]$Token)
    if (-not $Token -or -not $Url.StartsWith("https://")) { return @() }
    $pair = "x-access-token:$Token"
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($pair))
    return @("-c", "http.extraheader=AUTHORIZATION: basic $b64")
}

function Invoke-GitChecked {
    param([string[]]$GitArgs, [string]$WorkingDir = "", [string[]]$AuthArgs = @())
    $allArgs = @()
    if ($AuthArgs.Count -gt 0) { $allArgs += $AuthArgs }
    $allArgs += $GitArgs
    if ($WorkingDir) {
        & git -C $WorkingDir @allArgs
    } else {
        & git @allArgs
    }
    if ($LASTEXITCODE -ne 0) {
        throw "git 명령 실패 (exit $LASTEXITCODE): git $($GitArgs -join ' ')"
    }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git이 설치되어 있지 않습니다. (winget install Git.Git)"
}
if ($Branch.StartsWith("-") -or $Branch -notmatch '^[A-Za-z0-9._/-]+$') {
    throw "올바르지 않은 브랜치 이름: $Branch"
}

$tokenValue = if ($GitHubToken) { $GitHubToken } else { $env:AUTOBOT_GITHUB_TOKEN }
$pyInfo = Resolve-Python312 -Requested $PythonCmd
Write-Host "[1/6] Python $($pyInfo.Version) 확인 완료 ($($pyInfo.Exe) $($pyInfo.Args -join ' '))"

$Root = $Root.TrimEnd('\', '/')
$repoDir = Join-Path $Root "real_trading_bot"
$kisDir = Join-Path $Root "open-trading-api"
$venvDir = Join-Path $Root "venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$runtimeDir = Join-Path $Root "runtime"

New-Item -ItemType Directory -Force -Path $Root | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $runtimeDir "config") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $runtimeDir "data") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $runtimeDir "log") | Out-Null

$roleFile = Join-Path $runtimeDir "config\host_role.json"
if (-not (Test-Path $roleFile)) {
    '{"role":"standby","note":"자동 설치 기본값 - 실거래 PC에서만 주 호스트로 전환"}' | Set-Content -Path $roleFile -Encoding UTF8
    Write-Host "[2/6] host_role.json 생성 (standby)"
} else {
    Write-Host "[2/6] 기존 runtime 및 host_role.json 유지"
}

$authArgs = Get-AuthArgs -Url $RepoUrl -Token $tokenValue
if (-not (Test-Path (Join-Path $repoDir ".git"))) {
    if (Test-Path $repoDir) {
        throw "$repoDir 폴더가 이미 존재하지만 Git 저장소가 아닙니다."
    }
    Write-Host "[3/6] real_trading_bot 클론 중..."
    Invoke-GitChecked -GitArgs @("clone", "--branch", $Branch, $RepoUrl, $repoDir) -AuthArgs $authArgs
} else {
    $dirty = (& git -C $repoDir status --porcelain)
    if ($dirty) {
        Write-Warning "[3/6] real_trading_bot 작업트리에 미커밋 변경이 있어 git pull을 건너뜁니다."
    } else {
        Write-Host "[3/6] real_trading_bot 업데이트 중 ($Branch)..."
        $remoteUrl = (& git -C $repoDir remote get-url origin 2>$null)
        $pullAuth = Get-AuthArgs -Url ([string]$remoteUrl) -Token $tokenValue
        Invoke-GitChecked -WorkingDir $repoDir -GitArgs @("fetch", "origin", $Branch) -AuthArgs $pullAuth
        Invoke-GitChecked -WorkingDir $repoDir -GitArgs @("pull", "--ff-only", "origin", $Branch) -AuthArgs $pullAuth
    }
}

if (-not (Test-Path (Join-Path $kisDir ".git"))) {
    if (-not (Test-Path $kisDir)) {
        Write-Host "[4/6] open-trading-api 클론 중..."
        Invoke-GitChecked -GitArgs @("clone", $KisRepoUrl, $kisDir)
    } else {
        Write-Warning "[4/6] open-trading-api 폴더는 있으나 .git이 없어 건너뜁니다."
    }
} else {
    $kisDirty = (& git -C $kisDir status --porcelain)
    if (-not $kisDirty) {
        Write-Host "[4/6] open-trading-api 업데이트 확인 중..."
        & git -C $kisDir fetch origin 2>$null
        if ($LASTEXITCODE -eq 0) {
            & git -C $kisDir pull --ff-only 2>$null
        }
    } else {
        Write-Host "[4/6] open-trading-api 변경 있음 - 기존 상태 유지"
    }
}

if (-not (Test-Path $venvPython)) {
    Write-Host "[5/6] Python venv 생성 중: $venvDir"
    & $pyInfo.Exe @($pyInfo.Args) -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw "venv 생성 실패" }
} else {
    Write-Host "[5/6] 기존 venv 확인됨: $venvPython"
}

$reqFile = Join-Path $repoDir "AutoBot\requirements.txt"
$hashMarker = Join-Path $venvDir ".autobot-req.sha256"
if (-not $SkipPip -and (Test-Path $reqFile)) {
    $reqHash = (Get-FileHash -Path $reqFile -Algorithm SHA256).Hash.ToLowerInvariant()
    $prevHash = if (Test-Path $hashMarker) { (Get-Content $hashMarker -Raw).Trim().ToLowerInvariant() } else { "" }
    if ($reqHash -ne $prevHash) {
        Write-Host "[5/6] requirements.txt 설치/동기화 중..."
        & $venvPython -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw "pip 업그레이드 실패" }
        & $venvPython -m pip install -r $reqFile
        if ($LASTEXITCODE -ne 0) { throw "requirements.txt 설치 실패" }
        $reqHash | Set-Content -Path $hashMarker -Encoding ASCII -NoNewline
    } else {
        Write-Host "[5/6] requirements.txt 변경 없음 - pip 설치 생략"
    }
}

$kisYaml = Join-Path $env:USERPROFILE "KIS\config\kis_devlp.yaml"
$botCommit = (& git -C $repoDir rev-parse --short HEAD 2>$null)
$kisCommit = if (Test-Path (Join-Path $kisDir ".git")) { (& git -C $kisDir rev-parse --short HEAD 2>$null) } else { "-" }
Write-Host ""
Write-Host "=== [6/6] 준비 완료 ===" -ForegroundColor Green
Write-Host "  로컬 루트       : $Root"
Write-Host "  real_trading_bot: $botCommit ($Branch)"
Write-Host "  open-trading-api: $kisCommit"
Write-Host "  Python (venv)   : $venvPython"
Write-Host "  호스트 역할     : $roleFile"
if (Test-Path $kisYaml) {
    Write-Host "  KIS 설정        : 확인됨 ($kisYaml)"
} else {
    Write-Host "  KIS 설정        : 없음 ($kisYaml) -> 앱 'KIS 설정 가져오기' 또는 수동 복사 필요" -ForegroundColor Yellow
}
Write-Host "다음 단계: AutoBotHtsH/AutoBotH 설정·연결 탭에서 로컬 루트($Root)를 지정하고 [저장 후 연결]을 누르세요."
