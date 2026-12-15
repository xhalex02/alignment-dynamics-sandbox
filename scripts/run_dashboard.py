"""
대시보드 실행 스크립트

사용법:
    python scripts/run_dashboard.py
    
    또는
    
    streamlit run dashboard/app.py
"""

import subprocess
import sys
from pathlib import Path


def main():
    """대시보드 실행"""
    
    # 프로젝트 루트
    project_root = Path(__file__).parent.parent
    dashboard_path = project_root / "dashboard" / "app.py"
    
    if not dashboard_path.exists():
        print(f"❌ 대시보드 파일을 찾을 수 없습니다: {dashboard_path}")
        sys.exit(1)
    
    print("🚀 정렬 역학 대시보드 시작 중...")
    print(f"   경로: {dashboard_path}")
    print("   브라우저가 자동으로 열립니다.")
    print("   종료: Ctrl+C")
    print()
    
    try:
        subprocess.run([
            "streamlit", "run", 
            str(dashboard_path),
            "--server.headless", "false"
        ], check=True)
    except KeyboardInterrupt:
        print("\n👋 대시보드 종료")
    except subprocess.CalledProcessError as e:
        print(f"❌ 대시보드 실행 실패: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print("❌ streamlit이 설치되지 않았습니다.")
        print("   설치: pip install streamlit")
        sys.exit(1)


if __name__ == "__main__":
    main()
