# 프로젝트 백업 스크립트
# 사용법: .\scripts\backup.ps1

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$projectRoot = Split-Path -Parent $PSScriptRoot
$projectName = Split-Path -Leaf $projectRoot
$backupDir = Join-Path (Split-Path -Parent $projectRoot) "backups"
$backupFile = Join-Path $backupDir "${projectName}_${timestamp}.zip"

Write-Host "================================" -ForegroundColor Cyan
Write-Host "프로젝트 백업 시작" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "프로젝트: $projectName" -ForegroundColor Yellow
Write-Host "시간: $timestamp" -ForegroundColor Yellow
Write-Host ""

# 백업 디렉토리 생성
if (-not (Test-Path $backupDir)) {
    New-Item -ItemType Directory -Path $backupDir | Out-Null
    Write-Host "✓ 백업 디렉토리 생성: $backupDir" -ForegroundColor Green
}

# 압축 제외 항목
$excludePatterns = @(
    "__pycache__",
    "*.pyc",
    ".pytest_cache",
    "*.egg-info",
    ".git"
)

Write-Host "백업 중..." -ForegroundColor Yellow

# 임시 복사 (제외 항목 제거)
$tempDir = Join-Path $env:TEMP "backup_temp_$timestamp"
Copy-Item -Path $projectRoot -Destination $tempDir -Recurse

# 제외 항목 삭제
foreach ($pattern in $excludePatterns) {
    Get-ChildItem -Path $tempDir -Recurse -Force -Include $pattern | Remove-Item -Force -Recurse -ErrorAction SilentlyContinue
}

# 압축
Compress-Archive -Path "$tempDir\*" -DestinationPath $backupFile -Force

# 임시 디렉토리 삭제
Remove-Item -Path $tempDir -Recurse -Force

Write-Host ""
Write-Host "================================" -ForegroundColor Green
Write-Host "✓ 백업 완료!" -ForegroundColor Green
Write-Host "================================" -ForegroundColor Green
Write-Host ""
Write-Host "백업 파일: $backupFile" -ForegroundColor Cyan
Write-Host "크기: $((Get-Item $backupFile).Length / 1MB) MB" -ForegroundColor Cyan
Write-Host ""

# 테스트 옵션
$testBackup = Read-Host "백업 복원 테스트를 실행하시겠습니까? (y/n)"

if ($testBackup -eq "y" -or $testBackup -eq "Y") {
    Write-Host ""
    Write-Host "백업 복원 테스트 중..." -ForegroundColor Yellow
    
    $testDir = Join-Path $env:TEMP "backup_test_$timestamp"
    Expand-Archive -Path $backupFile -DestinationPath $testDir
    
    # pytest 실행
    Push-Location $testDir
    $testResult = & python -m pytest tests/ -v --tb=short 2>&1
    Pop-Location
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host ""
        Write-Host "✓ 복원 테스트 성공!" -ForegroundColor Green
        Write-Host "  - 모든 파일 복원됨" -ForegroundColor Green
        Write-Host "  - 테스트 통과" -ForegroundColor Green
    } else {
        Write-Host ""
        Write-Host "✗ 복원 테스트 실패!" -ForegroundColor Red
        Write-Host "  백업 파일에 문제가 있을 수 있습니다." -ForegroundColor Red
    }
    
    # 테스트 디렉토리 삭제
    Remove-Item -Path $testDir -Recurse -Force
    
    Write-Host ""
}

Write-Host "백업이 안전하게 저장되었습니다." -ForegroundColor Green
Write-Host "다음 고도화 작업을 진행해도 됩니다." -ForegroundColor Green
