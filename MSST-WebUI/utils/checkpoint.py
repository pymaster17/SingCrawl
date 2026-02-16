"""
Checkpoint Manager for Pipeline Stages

提供简单的断点恢复机制，用于大规模数据处理：
- 跟踪已完成的任务
- 程序中断后可从上次位置继续
- 自动跳过已处理的任务

使用示例:
    checkpoint = CheckpointManager(
        checkpoint_dir="checkpoints",
        stage_name="stage1",
        input_dir="/path/to/input"
    )
    
    # 获取待处理任务（自动排除已完成的）
    tasks = checkpoint.filter_pending_tasks(all_tasks)
    
    # 处理完成后标记
    checkpoint.mark_completed(task_id)
"""

import os
import json
import hashlib
from pathlib import Path
from typing import List, Set, Any
from datetime import datetime
import threading


class CheckpointManager:
    """断点管理器：用于跟踪处理进度并支持断点恢复"""
    
    def __init__(
        self,
        checkpoint_dir: str,
        stage_name: str,
        input_dir: str,
        auto_save_interval: int = 20,  # 每 20 个任务保存一次，减少 scancel 时丢失的进度
    ):
        """
        初始化断点管理器
        
        Args:
            checkpoint_dir: 断点文件保存目录
            stage_name: 阶段名称（如 stage1, stage2, stage3）
            input_dir: 输入目录路径（用于生成唯一的 checkpoint ID）
            auto_save_interval: 自动保存间隔（每处理 N 个任务保存一次）
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.stage_name = stage_name
        self.input_dir = input_dir
        self.auto_save_interval = auto_save_interval
        
        # 生成唯一的 checkpoint ID（基于阶段名和输入目录）
        input_hash = hashlib.md5(os.path.abspath(input_dir).encode()).hexdigest()[:8]
        self.checkpoint_id = f"{stage_name}_{input_hash}"
        self.checkpoint_file = self.checkpoint_dir / f"{self.checkpoint_id}.json"
        
        # 状态数据
        self.completed: Set[str] = set()  # 已完成的任务 ID
        self.processed_count = 0
        self.last_save_count = 0
        
        # 线程安全锁
        self._lock = threading.Lock()
        
        # 创建目录
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 尝试加载已有的 checkpoint
        self._load()
    
    def _load(self) -> bool:
        """加载已有的 checkpoint"""
        if not self.checkpoint_file.exists():
            return False
        
        try:
            with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 验证 checkpoint 是否匹配
            if data.get("stage_name") != self.stage_name:
                return False
            if data.get("input_dir") != os.path.abspath(self.input_dir):
                return False
            
            self.completed = set(data.get("completed", []))
            
            print(f"[Checkpoint] 已加载断点: {self.checkpoint_file.name}")
            print(f"  - 已完成: {len(self.completed)} 个任务")
            
            return True
        except Exception as e:
            print(f"[Checkpoint] 加载断点失败: {e}")
            return False
    
    def save(self, force: bool = False) -> None:
        """保存 checkpoint 到文件"""
        with self._lock:
            # 检查是否需要保存
            if not force and (self.processed_count - self.last_save_count) < self.auto_save_interval:
                return
            
            data = {
                "stage_name": self.stage_name,
                "input_dir": os.path.abspath(self.input_dir),
                "checkpoint_id": self.checkpoint_id,
                "last_updated": datetime.now().isoformat(),
                "completed": list(self.completed),
                "completed_count": len(self.completed),
            }
            
            # 先写临时文件再重命名（原子操作）
            temp_file = self.checkpoint_file.with_suffix('.tmp')
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            temp_file.rename(self.checkpoint_file)
            
            self.last_save_count = self.processed_count
    
    def get_task_id(self, task: Any) -> str:
        """
        从任务对象获取唯一 ID
        支持多种任务格式：
        - str: 直接使用
        - tuple: (audio_path, song_dir) -> 使用 song_dir 的 basename
        - dict: 使用 path 或 song_folder 字段
        """
        if isinstance(task, str):
            return task
        elif isinstance(task, tuple):
            # (audio_path, song_dir) 格式
            return os.path.basename(task[1]) if len(task) > 1 else task[0]
        elif isinstance(task, dict):
            if "song_folder" in task:
                return os.path.basename(task["song_folder"])
            elif "path" in task:
                return str(task["path"])
            elif "file_path" in task:
                return task["file_path"]
        
        # 默认使用字符串表示
        return str(task)
    
    def is_completed(self, task: Any) -> bool:
        """检查任务是否已完成"""
        task_id = self.get_task_id(task)
        with self._lock:
            return task_id in self.completed
    
    def filter_pending_tasks(self, tasks: List[Any]) -> List[Any]:
        """
        过滤出待处理的任务（排除已完成的）
        
        Args:
            tasks: 所有任务列表
        
        Returns:
            待处理任务列表
        """
        pending = []
        
        with self._lock:
            for task in tasks:
                task_id = self.get_task_id(task)
                if task_id not in self.completed:
                    pending.append(task)
        
        return pending
    
    def mark_completed(self, task: Any) -> None:
        """标记任务为已完成"""
        task_id = self.get_task_id(task)
        with self._lock:
            self.completed.add(task_id)
            self.processed_count += 1
        
        # 自动保存
        self.save()
    
    def mark_batch_completed(self, tasks: List[Any]) -> None:
        """批量标记任务为已完成"""
        with self._lock:
            for task in tasks:
                task_id = self.get_task_id(task)
                self.completed.add(task_id)
            self.processed_count += len(tasks)
        
        # 自动保存
        self.save()
    
    def get_completed_count(self) -> int:
        """获取已完成的任务数量"""
        with self._lock:
            return len(self.completed)
    
    def finalize(self) -> None:
        """处理结束时调用，保存最终状态"""
        self.save(force=True)
        print(f"\n[Checkpoint] 断点状态已保存: {self.checkpoint_file.name}")
        print(f"  - 已完成: {len(self.completed)} 个任务")
    
    def reset(self) -> None:
        """重置 checkpoint（清空所有记录）"""
        with self._lock:
            self.completed.clear()
            self.processed_count = 0
            self.last_save_count = 0
        
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
        
        print(f"[Checkpoint] 已重置: {self.checkpoint_file.name}")


def add_checkpoint_args(parser) -> None:
    """添加 checkpoint 相关的命令行参数到 ArgumentParser"""
    checkpoint_group = parser.add_argument_group("Checkpoint 断点恢复")
    checkpoint_group.add_argument(
        "--checkpoint_dir", type=str, default="checkpoints",
        help="断点文件保存目录 (default: checkpoints)"
    )
    checkpoint_group.add_argument(
        "--no_checkpoint", action="store_true",
        help="禁用断点恢复机制"
    )
    checkpoint_group.add_argument(
        "--reset_checkpoint", action="store_true",
        help="重置断点，从头开始处理"
    )
