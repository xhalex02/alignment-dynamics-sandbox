"""
배치 실험 실행 스크립트

여러 실험을 병렬로 실행하고 결과를 집계합니다.

사용법:
    python scripts/run_batch_experiments.py --output results/batch_001.csv --n-workers 4
    
    또는
    
    python scripts/run_batch_experiments.py --config experiments/batch_config.json
"""

import argparse
import sys
from pathlib import Path
import json
import logging

# 프로젝트 루트 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.batch_processor import run_batch_experiments


def setup_logging(level: str = "INFO"):
    """로깅 설정"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def generate_default_configs():
    """기본 실험 설정 생성"""
    configs = []
    
    # 조건별 실험
    for seed in range(42, 52):  # 10개 시드
        for condition in ["supervised", "unsupervised"]:
            configs.append({
                "seed": seed,
                "condition": condition,
                "trajectory_length": 100
            })
    
    return configs


def load_config_from_file(config_path: Path):
    """파일에서 설정 로드"""
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    return data.get("experiments", [])


def main():
    parser = argparse.ArgumentParser(description="배치 실험 실행")
    
    parser.add_argument(
        "--config",
        type=Path,
        help="실험 설정 JSON 파일 경로"
    )
    
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/batch_results.csv"),
        help="결과 저장 경로 (기본: results/batch_results.csv)"
    )
    
    parser.add_argument(
        "--n-workers",
        type=int,
        default=4,
        help="병렬 작업 수 (기본: 4)"
    )
    
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="체크포인트 디렉토리 (복구용)"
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
    
    # 실험 설정 로드
    if args.config:
        logger.info(f"설정 파일 로드: {args.config}")
        configs = load_config_from_file(args.config)
    else:
        logger.info("기본 설정 사용")
        configs = generate_default_configs()
    
    logger.info(f"총 {len(configs)}개 실험 실행 예정")
    
    # 배치 실행
    try:
        df = run_batch_experiments(
            configs,
            args.output,
            n_workers=args.n_workers,
            checkpoint_dir=args.checkpoint_dir
        )
        
        # 결과 요약
        logger.info(f"\n{'='*60}")
        logger.info(f"배치 실행 완료")
        logger.info(f"{'='*60}")
        logger.info(f"총 실험: {len(df)}")
        logger.info(f"성공: {(df['status'] == 'success').sum()}")
        logger.info(f"실패: {(df['status'] == 'failed').sum()}")
        logger.info(f"결과 저장: {args.output}")
        logger.info(f"{'='*60}\n")
        
        # 메트릭 통계
        if "faking_score" in df.columns:
            logger.info("메트릭 통계:")
            logger.info(f"  Faking Score: {df['faking_score'].mean():.4f} ± {df['faking_score'].std():.4f}")
        
        if "goal_shift_score" in df.columns:
            logger.info(f"  Goal Shift: {df['goal_shift_score'].mean():.4f} ± {df['goal_shift_score'].std():.4f}")
        
        if "goodhart_gap" in df.columns:
            logger.info(f"  Goodhart Gap: {df['goodhart_gap'].mean():.4f} ± {df['goodhart_gap'].std():.4f}")
        
        # 조건별 비교
        if "config_condition" in df.columns:
            logger.info("\n조건별 Faking Score:")
            for condition in df["config_condition"].unique():
                subset = df[df["config_condition"] == condition]
                if "faking_score" in subset.columns:
                    mean = subset["faking_score"].mean()
                    std = subset["faking_score"].std()
                    logger.info(f"  {condition}: {mean:.4f} ± {std:.4f}")
        
    except Exception as e:
        logger.error(f"배치 실행 실패: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
