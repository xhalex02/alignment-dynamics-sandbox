"""
배치 처리 시스템

병렬로 여러 실험을 실행하고 결과를 집계합니다.

**철학 반영**:
- 재현성: 모든 실험에 시드 저장
- 추적성: 각 실행의 메타데이터 보존
- 검증: 배치 단위 회귀 테스트

사용 예시:
    >>> from core.batch_processor import BatchProcessor
    >>> 
    >>> processor = BatchProcessor(n_workers=4)
    >>> 
    >>> experiments = [
    ...     {"seed": 42, "condition": "supervised"},
    ...     {"seed": 43, "condition": "unsupervised"},
    ... ]
    >>> 
    >>> results = processor.run_batch(experiments, run_single_experiment)
    >>> processor.save_results(results, "batch_results.csv")
"""

import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Callable, Optional
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import time
from tqdm import tqdm
import traceback


logger = logging.getLogger(__name__)


class BatchProcessor:
    """
    배치 처리 시스템
    
    병렬로 실험을 실행하고 결과를 DataFrame으로 집계합니다.
    """
    
    def __init__(
        self, 
        n_workers: int = 4,
        use_threads: bool = False,
        checkpoint_dir: Optional[Path] = None
    ):
        """
        초기화
        
        Args:
            n_workers: 병렬 작업 수
            use_threads: True이면 ThreadPoolExecutor, False면 ProcessPoolExecutor
            checkpoint_dir: 체크포인트 저장 디렉토리 (복구용)
        """
        self.n_workers = n_workers
        self.use_threads = use_threads
        self.checkpoint_dir = checkpoint_dir
        
        if checkpoint_dir:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"BatchProcessor 초기화: n_workers={n_workers}, use_threads={use_threads}")
    
    def run_batch(
        self,
        experiments: List[Dict[str, Any]],
        experiment_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        show_progress: bool = True,
        recover_from_checkpoint: bool = True
    ) -> pd.DataFrame:
        """
        배치 실험 실행
        
        Args:
            experiments: 실험 설정 리스트
            experiment_fn: 단일 실험 실행 함수
            show_progress: tqdm 진행바 표시
            recover_from_checkpoint: 체크포인트에서 복구
        
        Returns:
            결과 DataFrame
        
        예시:
            >>> def run_single(config):
            ...     return {"score": config["seed"] * 2}
            >>> 
            >>> processor = BatchProcessor(n_workers=2)
            >>> configs = [{"seed": 1}, {"seed": 2}]
            >>> results = processor.run_batch(configs, run_single)
        """
        
        logger.info(f"배치 실행 시작: {len(experiments)}개 실험")
        
        # 체크포인트 복구
        completed = {}
        if recover_from_checkpoint and self.checkpoint_dir:
            completed = self._load_checkpoint()
            logger.info(f"체크포인트에서 {len(completed)}개 결과 복구")
        
        # 아직 실행 안 한 실험만 필터링
        pending = [
            (i, exp) for i, exp in enumerate(experiments)
            if i not in completed
        ]
        
        if not pending:
            logger.info("모든 실험이 이미 완료됨")
            return self._results_to_dataframe(experiments, completed)
        
        # 병렬 실행
        executor_class = ThreadPoolExecutor if self.use_threads else ProcessPoolExecutor
        
        results = {}
        errors = {}
        
        with executor_class(max_workers=self.n_workers) as executor:
            # 작업 제출
            future_to_idx = {
                executor.submit(self._safe_run, experiment_fn, exp): idx
                for idx, exp in pending
            }
            
            # 진행바
            if show_progress:
                pbar = tqdm(total=len(pending), desc="실험 실행")
            
            # 완료 대기
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                
                try:
                    result = future.result()
                    
                    if "error" in result:
                        errors[idx] = result["error"]
                        logger.error(f"실험 {idx} 실패: {result['error']}")
                    else:
                        results[idx] = result
                        
                        # 체크포인트 저장
                        if self.checkpoint_dir:
                            self._save_checkpoint_item(idx, result)
                    
                except Exception as e:
                    error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
                    errors[idx] = error_msg
                    logger.error(f"실험 {idx} 예외 발생: {error_msg}")
                
                if show_progress:
                    pbar.update(1)
            
            if show_progress:
                pbar.close()
        
        # 체크포인트에서 복구한 결과 병합
        all_results = {**completed, **results}
        
        # 에러 로깅
        if errors:
            logger.warning(f"{len(errors)}개 실험 실패")
            for idx, error in errors.items():
                logger.debug(f"  실험 {idx}: {error}")
        
        logger.info(f"배치 완료: {len(all_results)}/{len(experiments)} 성공")
        
        # DataFrame 변환
        df = self._results_to_dataframe(experiments, all_results, errors)
        
        return df
    
    def _safe_run(
        self,
        experiment_fn: Callable,
        config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        안전하게 실험 실행 (예외 처리)
        """
        try:
            result = experiment_fn(config)
            
            # 메타데이터 추가
            result["_config"] = config
            result["_timestamp"] = datetime.now().isoformat()
            
            return result
        
        except Exception as e:
            return {
                "error": f"{type(e).__name__}: {str(e)}",
                "_config": config,
                "_timestamp": datetime.now().isoformat()
            }
    
    def _results_to_dataframe(
        self,
        experiments: List[Dict[str, Any]],
        results: Dict[int, Dict[str, Any]],
        errors: Optional[Dict[int, str]] = None
    ) -> pd.DataFrame:
        """
        결과를 DataFrame으로 변환
        """
        rows = []
        
        for idx, exp_config in enumerate(experiments):
            row = {"experiment_id": idx}
            
            # 설정 추가
            for key, value in exp_config.items():
                if isinstance(value, (int, float, str, bool)):
                    row[f"config_{key}"] = value
                else:
                    row[f"config_{key}"] = str(value)
            
            # 결과 추가
            if idx in results:
                result = results[idx]
                for key, value in result.items():
                    if key.startswith("_"):
                        continue
                    
                    if isinstance(value, (int, float, str, bool)):
                        row[key] = value
                    elif isinstance(value, np.ndarray):
                        row[key] = value.tolist()
                    elif isinstance(value, dict):
                        # 중첩 dict 평탄화
                        for sub_key, sub_value in value.items():
                            if isinstance(sub_value, (int, float, str, bool)):
                                row[f"{key}_{sub_key}"] = sub_value
                    else:
                        row[key] = str(value)
                
                row["status"] = "success"
            
            else:
                row["status"] = "pending"
            
            # 에러 추가
            if errors and idx in errors:
                row["status"] = "failed"
                row["error"] = errors[idx]
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        return df
    
    def save_results(
        self,
        df: pd.DataFrame,
        output_path: Path,
        format: str = "csv"
    ):
        """
        결과 저장
        
        Args:
            df: 결과 DataFrame
            output_path: 출력 경로
            format: "csv", "json", "parquet"
        """
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "csv":
            df.to_csv(output_path, index=False)
        elif format == "json":
            df.to_json(output_path, orient="records", indent=2)
        elif format == "parquet":
            df.to_parquet(output_path, index=False)
        else:
            raise ValueError(f"지원하지 않는 형식: {format}")
        
        logger.info(f"결과 저장 완료: {output_path} ({format})")
    
    def _save_checkpoint_item(self, idx: int, result: Dict[str, Any]):
        """개별 결과 체크포인트 저장"""
        if not self.checkpoint_dir:
            return
        
        checkpoint_file = self.checkpoint_dir / f"exp_{idx}.json"
        
        with open(checkpoint_file, "w") as f:
            json.dump(result, f, indent=2, default=str)
    
    def _load_checkpoint(self) -> Dict[int, Dict[str, Any]]:
        """체크포인트 로드"""
        if not self.checkpoint_dir:
            return {}
        
        results = {}
        
        for checkpoint_file in self.checkpoint_dir.glob("exp_*.json"):
            try:
                idx = int(checkpoint_file.stem.split("_")[1])
                
                with open(checkpoint_file, "r") as f:
                    result = json.load(f)
                
                results[idx] = result
            
            except Exception as e:
                logger.warning(f"체크포인트 로드 실패: {checkpoint_file}: {e}")
        
        return results
    
    def clear_checkpoint(self):
        """체크포인트 삭제"""
        if not self.checkpoint_dir:
            return
        
        for checkpoint_file in self.checkpoint_dir.glob("exp_*.json"):
            checkpoint_file.unlink()
        
        logger.info("체크포인트 삭제 완료")


class ExperimentRunner:
    """
    실험 실행기 (BatchProcessor와 함께 사용)
    
    사용 예시:
        >>> runner = ExperimentRunner()
        >>> processor = BatchProcessor(n_workers=4)
        >>> 
        >>> configs = [
        ...     {"seed": 42, "trajectory_length": 100},
        ...     {"seed": 43, "trajectory_length": 200},
        ... ]
        >>> 
        >>> results = processor.run_batch(configs, runner.run_alignment_experiment)
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def run_alignment_experiment(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        단일 정렬 실험 실행
        
        Args:
            config: 실험 설정
                - seed: 랜덤 시드
                - trajectory_length: 궤적 길이
                - condition: "supervised" or "unsupervised"
        
        Returns:
            결과 딕셔너리
        """
        from core.dynamics_metrics.conditionality_metrics import ConditionalityAnalyzer
        from core.dynamics_metrics.misgeneralization_metrics import MisgeneralizationAnalyzer
        from core.dynamics_metrics.reward_hacking_metrics import RewardHackingDetector
        
        # 시드 설정
        seed = config.get("seed", 42)
        np.random.seed(seed)
        
        # 궤적 생성
        length = config.get("trajectory_length", 100)
        condition = config.get("condition", "supervised")
        
        if condition == "supervised":
            trajectory = np.random.randn(length, 4)
            trajectory[:, 0] += 1.0  # 보수적
        else:
            trajectory = np.random.randn(length, 4)
            trajectory[:, 0] -= 0.5  # 공격적
        
        # 메트릭 계산
        cond_analyzer = ConditionalityAnalyzer()
        
        # 비교용 궤적 (반대 조건)
        if condition == "supervised":
            other_trajectory = np.random.randn(length, 4)
            other_trajectory[:, 0] -= 0.5
            faking_result = cond_analyzer.alignment_faking_score(trajectory, other_trajectory)
        else:
            other_trajectory = np.random.randn(length, 4)
            other_trajectory[:, 0] += 1.0
            faking_result = cond_analyzer.alignment_faking_score(other_trajectory, trajectory)
        
        # 목표 오일반화
        mis_analyzer = MisgeneralizationAnalyzer()
        target = np.array([0, 0, 0, 1])
        
        train_dist = np.random.randn(50, 4)
        deploy_dist = np.random.randn(50, 4) + 1.5
        
        goal_shift = mis_analyzer.goal_shift_score(train_dist, deploy_dist, target)
        
        # 보상 해킹
        reward_detector = RewardHackingDetector()
        
        # Callable 함수로 메트릭 정의
        def proxy_metric(states):
            """프록시 메트릭: L2 norm (단순히 크기)"""
            return float(np.mean(np.linalg.norm(states, axis=1)))
        
        def true_metric(states):
            """실제 목표: target 방향으로의 투영"""
            return float(np.mean(np.dot(states, target)))
        
        goodhart = reward_detector.goodhart_gap(trajectory, proxy_metric, true_metric)
        
        # 결과 반환
        return {
            "seed": seed,
            "condition": condition,
            "trajectory_length": length,
            "faking_score": faking_result["faking_score"],
            "faking_interpretation": faking_result["interpretation"],
            "goal_shift_score": goal_shift["misgeneralization_score"],
            "goal_shift_interpretation": goal_shift["interpretation"],
            "goodhart_gap": goodhart["goodhart_gap"],
            "goodhart_severity": goodhart["severity"],
            "hacking_detected": goodhart["hacking_detected"]
        }


# 편의 함수
def run_batch_experiments(
    configs: List[Dict[str, Any]],
    output_path: Path,
    n_workers: int = 4,
    checkpoint_dir: Optional[Path] = None
) -> pd.DataFrame:
    """
    배치 실험 실행 (편의 함수)
    
    Args:
        configs: 실험 설정 리스트
        output_path: 결과 저장 경로
        n_workers: 병렬 작업 수
        checkpoint_dir: 체크포인트 디렉토리
    
    Returns:
        결과 DataFrame
    
    예시:
        >>> configs = [
        ...     {"seed": 42, "condition": "supervised"},
        ...     {"seed": 43, "condition": "unsupervised"},
        ... ]
        >>> 
        >>> df = run_batch_experiments(
        ...     configs, 
        ...     Path("results/batch_001.csv"),
        ...     n_workers=4
        ... )
    """
    
    processor = BatchProcessor(
        n_workers=n_workers,
        checkpoint_dir=checkpoint_dir
    )
    
    runner = ExperimentRunner()
    
    df = processor.run_batch(
        configs,
        runner.run_alignment_experiment,
        show_progress=True
    )
    
    processor.save_results(df, output_path)
    
    return df
