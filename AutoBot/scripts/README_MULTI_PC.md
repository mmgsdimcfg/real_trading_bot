# 다중 PC 로컬 AutoBot 설치 및 GitHub 연동 가이드

`AutoBotHtsH` / `AutoBotH` 설치파일에는 Electron UI만 포함되며, 로컬 자동매매(`r003`) 실행 시 아래 폴더 구조를 사용합니다.

```text
<로컬 루트> (예: D:\Trading 또는 D:\make_utils\Trading)
├── real_trading_bot\   # 본 저장소 (AutoBot Python + AutoBotHtsH/AutoBotH 소스)
├── open-trading-api\   # KIS 공식 Python SDK
├── venv\               # Python 3.12+ 가상환경
└── runtime\            # PC별 설정·데이터·로그 (Git 제외)
```

---

## 1. 새 PC 최초 1회 설치

### 방법 A) PowerShell 스크립트 사용 (권장)
1. 필수 프로그램 설치:
   - Python 3.12+: `winget install Python.Python.3.12`
   - Git: `winget install Git.Git`
2. 이 PC가 **실행 전용 PC**라면 GitHub에서 `real_trading_bot` 저장소에 대한 **Read-only Fine-grained PAT** (`Contents: Read-only`)을 발급받습니다.
3. PowerShell에서 부트스트랩 실행:
   ```powershell
   $env:AUTOBOT_GITHUB_TOKEN = "<Read-only PAT>"
   powershell -ExecutionPolicy Bypass -File .\AutoBot\scripts\bootstrap_local.ps1 -Root D:\Trading
   ```
   *(SSH 키가 이미 설정된 개발 PC라면 `-RepoUrl git@github.com:mmgsdimcfg/real_trading_bot.git` 사용 가능)*
4. KIS API 인증 파일(`%USERPROFILE%\KIS\config\kis_devlp.yaml`)을 기존 PC에서 수동 복사하거나, 앱의 **[KIS 설정 가져오기]**를 실행합니다.

### 방법 B) `AutoBotHtsH` 앱 안에서 자동 설치
1. `AutoBotHtsH` 실행 → **설정·연결** → 실행 위치 **이 PC (로컬)** 선택.
2. **로컬 루트 폴더** 입력(예: `D:\Trading`).
3. **GitHub 연동 옵션**에서 저장소 URL과 일회성 Read-only PAT 입력(비공개 저장소 HTTPS 접속 시에만 필요, 저장되지 않음).
4. **[로컬 환경 자동 설치 / 보완]** 클릭.

---

## 2. 이후 코드 동기화·업데이트

1. 로컬 `r003` 봇을 **정지**합니다(실행 중에는 업데이트가 차단됩니다).
2. 앱의 **[GitHub에서 AutoBot 업데이트]**를 클릭하거나, 터미널에서 `bootstrap_local.ps1 -Root <로컬 루트>`를 다시 실행합니다.
3. `AutoBot\requirements.txt`의 SHA-256 해시가 바뀐 경우에만 `venv` 패키지를 자동 재설치합니다.

---

## 3. 보안 및 다중 PC 충돌 방지 원칙

- **GitHub에 절대 올리지 않을 파일**: `%USERPROFILE%\KIS\config\kis_devlp.yaml`, KIS 앱키/토큰, `runtime\data\`, `runtime\log\`, `.ai-handoff\`.
- **실행 전용 PC**: 반드시 Read-only PAT 또는 Read-only Deploy Key만 사용해 의도치 않은 코드 push를 차단합니다.
- **동시 실주문 방지**: 부트스트랩은 새 PC의 `runtime\config\host_role.json`을 기본 `standby`로 생성합니다. 한 계좌를 여러 PC에 세팅할 때는 **항상 1대만 `primary`(실주문)**로 운용하세요.
