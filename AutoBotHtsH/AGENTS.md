# AutoBotHtsH 릴리스 규칙

- AutoBotHtsH 변경에 Git 커밋이 필요하면 커밋 전에 `version.txt`의 버전을 변경 범위에 맞게 올린다. 같은 버전의 빌드 재배포는 빌드 번호를 올리고, 버전 번호를 올릴 때는 빌드 번호를 `001`부터 시작한다.
- `node scripts/version.cjs`로 `package.json`에 동기화하고 해당 버전의 릴리스 안내를 추가한다. 변경과 버전 파일을 검증하고 함께 커밋한다.
- 커밋 후 `npm run release`로 AutoBotHtsH를 빌드하고 설정된 업데이트 피드에 게시한다. 게시 결과와 피드의 버전 및 빌드 번호를 확인한다.
