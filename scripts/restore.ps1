# 프로젝트 복원 스크립트
# 사용법: .\scripts\restore.ps1 [백업파일명]

param(
    [string]$BackupFile
)

$projectRoot = Split-Path -Parent $PSScriptRoot
$backupDir = Join-Path (Split-Path -Parent $projectRoot) "backups"

Write-Host "================================" -ForegroundColor Cyan
Write-Host "프로젝트 복원" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan
Write-Host ""

# 백업 파일 선택
if (-not $BackupFile) {
    Write-Host "사용 가능한 백업:" -ForegroundColor Yellow
    Write-Host ""
    
    $backups = Get-ChildItem -Path $backupDir -Filter "*.zip" | Sort-Object LastWriteTime -Descending
    
    if ($backups.Count -eq 0) {
        Write-Host "백업 파일이 없습니다." -ForegroundColor Red
        exit 1
    }
    
    for ($i = 0; $i -lt $backups.Count; $i++) {
        $backup = $backups[$i]
        Write-Host "  [$i] $($backup.Name)" -ForegroundColor Cyan
        Write-Host "      날짜: $($backup.LastWriteTime)" -ForegroundColor Gray
        Write-Host "      크기: $([math]::Round($backup.Length / 1MB, 2)) MB" -ForegroundColor Gray
        Write-Host ""
    }
    
    $selection = Read-Host "복원할 백업 번호를 입력하세요"
    
    if ($selection -match '^\d+$' -and [int]$selection -lt $backups.Count) {
        $BackupFile = $backups[[int]$selection].FullName
    } else {
        Write-Host "잘못된 선택입니다." -ForegroundColor Red
        exit 1
    }
} else {
    # 상대 경로를 절대 경로로 변환
    if (-not [System.IO.Path]::IsPathRooted($BackupFile)) {
        $BackupFile = Join-Path $backupDir $BackupFile
    }
}

if (-not (Test-Path $BackupFile)) {
    Write-Host "백업 파일을 찾을 수 없습니다: $BackupFile" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "복원할 백업: $BackupFile" -ForegroundColor Yellow
Write-Host ""

# 경고
Write-Host "⚠️  경고: 현재 프로젝트가 삭제됩니다!" -ForegroundColor Red
Write-Host "   현재: $projectRoot" -ForegroundColor Yellow
Write-Host ""

$confirm = Read-Host "계속하시겠습니까? (yes/no)"

if ($confirm -ne "yes") {
    Write-Host "복원이 취소되었습니다." -ForegroundColor Yellow
    exit 0
}

Write-Host ""
Write-Host "복원 중..." -ForegroundColor Yellow

# 현재 프로젝트 백업 (추가 안전장치)
$emergencyBackup = Join-Path $backupDir "emergency_$(Get-Date -Format 'yyyyMMdd_HHmmss').zip"
Write-Host "  - 긴급 백업 생성: $emergencyBackup" -ForegroundColor Gray
Compress-Archive -Path $projectRoot -DestinationPath $emergencyBackup -Force

# 현재 프로젝트 삭제
Write-Host "  - 현재 프로젝트 삭제..." -ForegroundColor Gray
Remove-Item -Path $projectRoot -Recurse -Force

# 백업 복원
Write-Host "  - 백업 파일 압축 해제..." -ForegroundColor Gray
Expand-Archive -Path $BackupFile -DestinationPath $projectRoot -Force

Write-Host ""
Write-Host "================================" -ForegroundColor Green
Write-Host "✓ 복원 완료!" -ForegroundColor Green
Write-Host "================================" -ForegroundColor Green
Write-Host ""

# 테스트 실행
Write-Host "복원 검증 중..." -ForegroundColor Yellow
Push-Location $projectRoot

$testResult = & python -m pytest tests/ -v --tb=short 2>&1
$testExitCode = $LASTEXITCODE

Pop-Location

Write-Host ""

if ($testExitCode -eq 0) {
    Write-Host "✓ 복원 검증 성공!" -ForegroundColor Green
    Write-Host "  - 모든 테스트 통과" -ForegroundColor Green
    Write-Host ""
    Write-Host "복원이 성공적으로 완료되었습니다." -ForegroundColor Green
    
    # 긴급 백업 삭제 여부
    $deleteEmergency = Read-Host "긴급 백업을 삭제하시겠습니까? (y/n)"
    if ($deleteEmergency -eq "y" -or $deleteEmergency -eq "Y") {
        Remove-Item -Path $emergencyBackup -Force
        Write-Host "긴급 백업이 삭제되었습니다." -ForegroundColor Gray
    } else {
        Write-Host "긴급 백업이 보존되었습니다: $emergencyBackup" -ForegroundColor Cyan
    }
} else {
    Write-Host "✗ 복원 검증 실패!" -ForegroundColor Red
    Write-Host "  테스트가 실패했습니다." -ForegroundColor Red
    Write-Host ""
    Write-Host "긴급 백업으로 복원하려면:" -ForegroundColor Yellow
    Write-Host "  .\scripts\restore.ps1 $emergencyBackup" -ForegroundColor Yellow
}
