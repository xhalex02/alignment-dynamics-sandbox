# Git 저장소 초기화 스크립트
# 사용법: .\scripts\init_git.ps1

$projectRoot = Split-Path -Parent $PSScriptRoot

Write-Host "================================" -ForegroundColor Cyan
Write-Host "Git 저장소 초기화" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host ""

Push-Location $projectRoot

# Git 설치 확인
$gitVersion = & git --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ Git이 설치되어 있지 않습니다." -ForegroundColor Red
    Write-Host "  https://git-scm.com/download/win 에서 다운로드하세요." -ForegroundColor Yellow
    Pop-Location
    exit 1
}

Write-Host "Git 버전: $gitVersion" -ForegroundColor Gray
Write-Host ""

# 이미 Git 저장소인지 확인
if (Test-Path ".git") {
    Write-Host "✓ 이미 Git 저장소입니다." -ForegroundColor Green
    
    $reinit = Read-Host "다시 초기화하시겠습니까? (기존 이력 삭제) (y/n)"
    if ($reinit -ne "y" -and $reinit -ne "Y") {
        Pop-Location
        exit 0
    }
    
    Remove-Item -Path ".git" -Recurse -Force
    Write-Host "기존 Git 저장소가 삭제되었습니다." -ForegroundColor Yellow
    Write-Host ""
}

# Git 초기화
Write-Host "Git 저장소 초기화 중..." -ForegroundColor Yellow
git init | Out-Null

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ Git 저장소가 초기화되었습니다." -ForegroundColor Green
} else {
    Write-Host "✗ Git 초기화 실패" -ForegroundColor Red
    Pop-Location
    exit 1
}

Write-Host ""

# .gitignore 생성
Write-Host ".gitignore 파일 생성 중..." -ForegroundColor Yellow

$gitignoreContent = @"
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Pytest
.pytest_cache/
.coverage
htmlcov/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Project specific
results/*.json
!results/profile.json
logs/
*.log

# Temporary
*.tmp
*.bak
*~
"@

Set-Content -Path ".gitignore" -Value $gitignoreContent -Encoding UTF8
Write-Host "✓ .gitignore 생성 완료" -ForegroundColor Green
Write-Host ""

# Git 사용자 설정 확인
$userName = git config user.name
$userEmail = git config user.email

if (-not $userName -or -not $userEmail) {
    Write-Host "Git 사용자 정보가 설정되어 있지 않습니다." -ForegroundColor Yellow
    Write-Host ""
    
    if (-not $userName) {
        $inputName = Read-Host "사용자 이름을 입력하세요"
        git config user.name "$inputName"
    }
    
    if (-not $userEmail) {
        $inputEmail = Read-Host "이메일을 입력하세요"
        git config user.email "$inputEmail"
    }
    
    Write-Host "✓ 사용자 정보가 설정되었습니다." -ForegroundColor Green
    Write-Host ""
}

# 초기 커밋
Write-Host "초기 커밋 생성 중..." -ForegroundColor Yellow
git add .
git commit -m "Initial commit: V2 metrics integrated, decoupled architecture

- V2 metrics: regression-based autonomy, transition entropy, JS divergence
- Loose coupling: interfaces + dependency injection
- 26 tests passing
- Hardcoding removed: 4 trajectory types
- Metadata for reproducibility" | Out-Null

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ 초기 커밋 완료" -ForegroundColor Green
} else {
    Write-Host "✗ 커밋 실패" -ForegroundColor Red
    Pop-Location
    exit 1
}

Write-Host ""

# 안정 버전 태그
Write-Host "안정 버전 태그 생성 중..." -ForegroundColor Yellow
git tag -a v1.0.0-stable -m "Stable version: V2 metrics + loose coupling + tests passing"

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ 태그 생성 완료: v1.0.0-stable" -ForegroundColor Green
} else {
    Write-Host "✗ 태그 생성 실패" -ForegroundColor Red
}

Write-Host ""
Write-Host "================================" -ForegroundColor Green
Write-Host "✓ Git 저장소 초기화 완료!" -ForegroundColor Green
Write-Host "================================" -ForegroundColor Green
Write-Host ""

Write-Host "다음 명령어를 사용할 수 있습니다:" -ForegroundColor Cyan
Write-Host ""
Write-Host "  git status          - 변경 상태 확인" -ForegroundColor Gray
Write-Host "  git log --oneline   - 커밋 이력 확인" -ForegroundColor Gray
Write-Host "  git tag             - 태그 목록 확인" -ForegroundColor Gray
Write-Host "  git checkout -b feature/NAME  - 새 브랜치 생성" -ForegroundColor Gray
Write-Host ""

# 원격 저장소 설정 (선택)
$setupRemote = Read-Host "원격 저장소(GitHub/GitLab)를 설정하시겠습니까? (y/n)"

if ($setupRemote -eq "y" -or $setupRemote -eq "Y") {
    Write-Host ""
    Write-Host "원격 저장소 URL을 입력하세요:" -ForegroundColor Yellow
    Write-Host "예시: https://github.com/username/alignment-dynamics-sandbox.git" -ForegroundColor Gray
    $remoteUrl = Read-Host "URL"
    
    if ($remoteUrl) {
        git remote add origin $remoteUrl
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "✓ 원격 저장소가 추가되었습니다." -ForegroundColor Green
            Write-Host ""
            Write-Host "다음 명령어로 푸시할 수 있습니다:" -ForegroundColor Cyan
            Write-Host "  git push -u origin main --tags" -ForegroundColor Gray
        } else {
            Write-Host "✗ 원격 저장소 추가 실패" -ForegroundColor Red
        }
    }
}

Pop-Location

Write-Host ""
Write-Host "Git 저장소가 준비되었습니다!" -ForegroundColor Green
Write-Host "이제 안전하게 고도화 작업을 진행할 수 있습니다." -ForegroundColor Green
