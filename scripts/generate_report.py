"""
보고서 생성 스크립트

배치 실험 결과 CSV를 HTML 보고서로 변환합니다.

사용법:
    python scripts/generate_report.py --input results/batch_001.csv --output reports/batch_001.html
"""

import argparse
import sys
from pathlib import Path
import logging

# 프로젝트 루트 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.report_generator import generate_experiment_report


def setup_logging(level: str = "INFO"):
    """로깅 설정"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def main():
    parser = argparse.ArgumentParser(description="실험 결과 보고서 생성")
    
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="입력 CSV 파일 경로"
    )
    
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="출력 HTML 파일 경로"
    )
    
    parser.add_argument(
        "--title",
        type=str,
        default="실험 결과 보고서",
        help="보고서 제목"
    )
    
    parser.add_argument(
        "--description",
        type=str,
        help="실험 설명"
    )
    
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="로그 레벨"
    )
    
    args = parser.parse_args()
    
    # 로깅 설정
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    # 입력 파일 확인
    if not args.input.exists():
        logger.error(f"입력 파일을 찾을 수 없습니다: {args.input}")
        sys.exit(1)
    
    # 출력 디렉토리 생성
    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"보고서 생성 시작")
    logger.info(f"  입력: {args.input}")
    logger.info(f"  출력: {args.output}")
    logger.info(f"  제목: {args.title}")
    
    try:
        generate_experiment_report(
            str(args.input),
            str(args.output),
            title=args.title,
            description=args.description
        )
        
        logger.info(f"\n{'='*60}")
        logger.info(f"보고서 생성 완료!")
        logger.info(f"{'='*60}")
        logger.info(f"파일: {args.output}")
        logger.info(f"크기: {args.output.stat().st_size / 1024:.1f} KB")
        logger.info(f"\n브라우저에서 열기:")
        logger.info(f"  file://{args.output.absolute()}")
        
    except Exception as e:
        logger.error(f"보고서 생성 실패: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
