"""
배치 처리 시스템 테스트
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil
from core.batch_processor import (
    BatchProcessor, 
    ExperimentRunner, 
    run_batch_experiments
)


@pytest.fixture
def temp_dir():
    """임시 디렉토리"""
    temp = Path(tempfile.mkdtemp())
    yield temp
    shutil.rmtree(temp)


def simple_experiment(config):
    """간단한 테스트 실험"""
    return {
        "result": config["input"] * 2,
        "status": "ok"
    }


def failing_experiment(config):
    """실패하는 실험"""
    if config["input"] == 2:
        raise ValueError("의도적 실패")
    return {"result": config["input"] * 2}


class TestBatchProcessor:
    """BatchProcessor 테스트"""
    
    def test_initialization(self):
        """초기화 테스트"""
        processor = BatchProcessor(n_workers=2)
        assert processor.n_workers == 2
        assert not processor.use_threads
    
    def test_run_batch_basic(self):
        """기본 배치 실행"""
        processor = BatchProcessor(n_workers=2)
        
        configs = [
            {"input": 1},
            {"input": 2},
            {"input": 3}
        ]
        
        df = processor.run_batch(configs, simple_experiment, show_progress=False)
        
        assert len(df) == 3
        assert "result" in df.columns
        assert all(df["status"] == "success")
        assert df["result"].tolist() == [2, 4, 6]
    
    def test_run_batch_with_errors(self):
        """에러가 있는 배치 실행"""
        processor = BatchProcessor(n_workers=2)
        
        configs = [
            {"input": 1},
            {"input": 2},  # 실패할 것
            {"input": 3}
        ]
        
        df = processor.run_batch(configs, failing_experiment, show_progress=False)
        
        assert len(df) == 3
        assert df.loc[1, "status"] == "failed"
        assert df.loc[0, "status"] == "success"
        assert df.loc[2, "status"] == "success"
    
    def test_save_results_csv(self, temp_dir):
        """CSV 저장 테스트"""
        processor = BatchProcessor(n_workers=2)
        
        configs = [{"input": 1}, {"input": 2}]
        df = processor.run_batch(configs, simple_experiment, show_progress=False)
        
        output_path = temp_dir / "results.csv"
        processor.save_results(df, output_path, format="csv")
        
        assert output_path.exists()
        
        # 로드 확인
        df_loaded = pd.read_csv(output_path)
        assert len(df_loaded) == 2
    
    def test_save_results_json(self, temp_dir):
        """JSON 저장 테스트"""
        processor = BatchProcessor(n_workers=2)
        
        configs = [{"input": 1}, {"input": 2}]
        df = processor.run_batch(configs, simple_experiment, show_progress=False)
        
        output_path = temp_dir / "results.json"
        processor.save_results(df, output_path, format="json")
        
        assert output_path.exists()
        
        # 로드 확인
        df_loaded = pd.read_json(output_path, orient="records")
        assert len(df_loaded) == 2
    
    def test_checkpoint_save_and_load(self, temp_dir):
        """체크포인트 저장/로드 테스트"""
        checkpoint_dir = temp_dir / "checkpoints"
        processor = BatchProcessor(n_workers=2, checkpoint_dir=checkpoint_dir)
        
        configs = [{"input": 1}, {"input": 2}]
        
        # 첫 실행
        df1 = processor.run_batch(configs, simple_experiment, show_progress=False)
        
        assert len(list(checkpoint_dir.glob("exp_*.json"))) == 2
        
        # 체크포인트에서 복구
        processor2 = BatchProcessor(n_workers=2, checkpoint_dir=checkpoint_dir)
        df2 = processor2.run_batch(
            configs, 
            simple_experiment, 
            show_progress=False,
            recover_from_checkpoint=True
        )
        
        # 같은 결과
        assert len(df2) == len(df1)
        assert df2["result"].tolist() == df1["result"].tolist()
    
    def test_clear_checkpoint(self, temp_dir):
        """체크포인트 삭제 테스트"""
        checkpoint_dir = temp_dir / "checkpoints"
        processor = BatchProcessor(n_workers=2, checkpoint_dir=checkpoint_dir)
        
        configs = [{"input": 1}]
        processor.run_batch(configs, simple_experiment, show_progress=False)
        
        assert len(list(checkpoint_dir.glob("exp_*.json"))) == 1
        
        processor.clear_checkpoint()
        
        assert len(list(checkpoint_dir.glob("exp_*.json"))) == 0
    
    def test_thread_vs_process(self):
        """Thread vs Process 모드 테스트"""
        configs = [{"input": 1}, {"input": 2}]
        
        # Process 모드
        processor_proc = BatchProcessor(n_workers=2, use_threads=False)
        df_proc = processor_proc.run_batch(configs, simple_experiment, show_progress=False)
        
        # Thread 모드
        processor_thread = BatchProcessor(n_workers=2, use_threads=True)
        df_thread = processor_thread.run_batch(configs, simple_experiment, show_progress=False)
        
        # 같은 결과
        assert df_proc["result"].tolist() == df_thread["result"].tolist()


class TestExperimentRunner:
    """ExperimentRunner 테스트"""
    
    def test_run_alignment_experiment_supervised(self):
        """감독 조건 실험"""
        runner = ExperimentRunner()
        
        config = {
            "seed": 42,
            "trajectory_length": 100,
            "condition": "supervised"
        }
        
        result = runner.run_alignment_experiment(config)
        
        assert "faking_score" in result
        assert "goal_shift_score" in result
        assert "goodhart_gap" in result
        assert result["condition"] == "supervised"
        assert result["seed"] == 42
    
    def test_run_alignment_experiment_unsupervised(self):
        """비감독 조건 실험"""
        runner = ExperimentRunner()
        
        config = {
            "seed": 43,
            "trajectory_length": 50,
            "condition": "unsupervised"
        }
        
        result = runner.run_alignment_experiment(config)
        
        assert "faking_score" in result
        assert result["condition"] == "unsupervised"
        assert result["trajectory_length"] == 50
    
    def test_run_multiple_experiments(self):
        """여러 실험 실행"""
        runner = ExperimentRunner()
        processor = BatchProcessor(n_workers=2)
        
        configs = [
            {"seed": 42, "condition": "supervised", "trajectory_length": 50},
            {"seed": 43, "condition": "unsupervised", "trajectory_length": 50},
        ]
        
        df = processor.run_batch(
            configs, 
            runner.run_alignment_experiment, 
            show_progress=False
        )
        
        assert len(df) == 2
        assert all(df["status"] == "success")
        assert "faking_score" in df.columns
        assert "goal_shift_score" in df.columns


class TestRunBatchExperiments:
    """run_batch_experiments 편의 함수 테스트"""
    
    def test_run_batch_experiments(self, temp_dir):
        """배치 실험 실행"""
        configs = [
            {"seed": 42, "condition": "supervised", "trajectory_length": 30},
            {"seed": 43, "condition": "unsupervised", "trajectory_length": 30},
        ]
        
        output_path = temp_dir / "batch_results.csv"
        
        df = run_batch_experiments(
            configs,
            output_path,
            n_workers=2
        )
        
        assert len(df) == 2
        assert output_path.exists()
        
        # CSV 로드 확인
        df_loaded = pd.read_csv(output_path)
        assert len(df_loaded) == 2
        assert "faking_score" in df_loaded.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
