"""
Training process management for ai-toolkit integration.

Handles subprocess execution, log monitoring, and progress tracking.
"""


def _shared_repo_path(relative):
    from pathlib import Path
    import subprocess
    checkout = next(parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists())
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=checkout, text=True,
    ).strip()
    return str(Path(common).parent / relative)


import asyncio
import subprocess
import re
import os
from pathlib import Path
from typing import Optional, Callable, Dict, Any
from datetime import datetime


class TrainingProcess:
    """Manages a single training process."""

    def __init__(
        self,
        run_id: int,
        config_path: str,
        output_dir: str,
        venv_python: str = None,
    ):
        """
        Initialize training process.

        Args:
            run_id: Training run ID
            config_path: Path to YAML config file
            output_dir: Output directory for checkpoints
            venv_python: Path to venv Python executable (defaults to <REPO_ROOT>\\venv\\Scripts\\python.exe)
        """
        self.run_id = run_id
        self.config_path = config_path
        self.output_dir = output_dir
        self.venv_python = venv_python or _shared_repo_path('venv/Scripts/python.exe')

        self.process: Optional[subprocess.Popen] = None
        self.is_running = False
        self.is_user_stopped = False  # Track if user requested stop
        self.current_step = 0
        self.current_loss: Optional[float] = None
        self.current_lr: Optional[float] = None

    async def start(
        self,
        progress_callback: Optional[Callable[[int, float, float], None]] = None,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        """
        Start training process.

        Args:
            progress_callback: Callback(step, loss, lr) for progress updates
            log_callback: Callback(log_line) for log streaming
        """
        if self.is_running:
            raise RuntimeError("Training process is already running")

        # Construct SushiUI training command
        # Run as script directly instead of module
        backend_dir = Path(__file__).parent.parent.parent
        train_runner_path = backend_dir / "core" / "training" / "train_runner.py"

        cmd = [
            self.venv_python,
            str(train_runner_path),
            self.config_path,
            str(self.run_id),
        ]

        # Set environment variables
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"  # Disable buffering for real-time logs
        # Add backend directory to PYTHONPATH so imports work
        env["PYTHONPATH"] = str(backend_dir) + os.pathsep + env.get("PYTHONPATH", "")

        # Start asyncio subprocess (non-blocking)
        # Increase buffer limit to handle long tqdm progress bars (default is 64KB)
        self.process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            cwd=str(backend_dir),
            limit=1024 * 1024,  # 1MB buffer to handle long progress bars
        )

        self.is_running = True

        # Monitor logs in background
        asyncio.create_task(self._monitor_logs(progress_callback, log_callback))

    async def _monitor_logs(
        self,
        progress_callback: Optional[Callable[[int, float, float], None]],
        log_callback: Optional[Callable[[str], None]],
    ) -> None:
        """
        Monitor training logs and extract progress information.

        Args:
            progress_callback: Callback for progress updates
            log_callback: Callback for log streaming
        """
        if not self.process or not self.process.stdout:
            return

        # Regex patterns for log parsing
        step_pattern = re.compile(r"step:\s*(\d+)")
        loss_pattern = re.compile(r"loss:\s*([\d.]+)")
        lr_pattern = re.compile(r"lr:\s*([\d.e-]+)")

        try:
            # Use async iteration for non-blocking I/O
            while True:
                try:
                    line_bytes = await self.process.stdout.readline()
                except (asyncio.LimitOverrunError, ValueError) as e:
                    # Line too long (exceeds buffer limit)
                    # This can happen with very long progress bars or debug output
                    # ValueError is raised as a wrapper for LimitOverrunError in some Python versions
                    print(f"[Training] Warning: Skipping oversized log line (buffer overflow: {type(e).__name__})")
                    # Read and discard the oversized line in chunks until we find a newline
                    try:
                        while True:
                            chunk = await self.process.stdout.read(8192)
                            if not chunk or b'\n' in chunk:
                                break
                    except Exception as read_error:
                        print(f"[Training] Warning: Error while discarding oversized line: {read_error}")
                        # If we can't even read chunks, skip and continue
                    continue

                if not line_bytes:
                    break

                # Decode with error handling (ignore invalid UTF-8 bytes)
                try:
                    line = line_bytes.decode('utf-8').strip()
                except UnicodeDecodeError as e:
                    # Log the problematic bytes for debugging
                    print(f"[Training] UnicodeDecodeError at position {e.start}-{e.end}: {line_bytes[max(0, e.start-10):e.end+10].hex()}")
                    print(f"[Training] Full line (hex): {line_bytes.hex()}")
                    # Replace invalid bytes and continue
                    line = line_bytes.decode('utf-8', errors='replace').strip()

                # Send log to callback
                if log_callback:
                    log_callback(line)

                # Parse progress information
                step_match = step_pattern.search(line)
                loss_match = loss_pattern.search(line)
                lr_match = lr_pattern.search(line)

                if step_match:
                    self.current_step = int(step_match.group(1))

                if loss_match:
                    self.current_loss = float(loss_match.group(1))

                if lr_match:
                    self.current_lr = float(lr_match.group(1))

                # Trigger progress callback
                if progress_callback and step_match:
                    progress_callback(
                        self.current_step,
                        self.current_loss or 0.0,
                        self.current_lr or 0.0,
                    )

            # Wait for process to complete (async)
            returncode = await self.process.wait()

            # Check if process failed (but distinguish user stop from error)
            if returncode != 0:
                print(f"[Training] Process exited with code {returncode}")
                if self.is_user_stopped:
                    print(f"[Training] Process was stopped by user")
                    # Signal stopped status (step=-2 indicates user stop)
                    if progress_callback:
                        progress_callback(-2, 0.0, 0.0)
                else:
                    print(f"[Training] Process failed")
                    # Signal failure (step=-1 indicates error)
                    if progress_callback:
                        progress_callback(-1, 0.0, 0.0)

        except Exception as e:
            print(f"[Training] Error monitoring logs: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self.is_running = False
            print(f"[Training] Process monitoring ended. Final returncode: {self.process.returncode if self.process else 'N/A'}")

    async def stop(self) -> None:
        """Stop training process."""
        if self.process and self.is_running:
            print(f"[Training] Stopping process (user requested)")
            self.is_user_stopped = True  # Mark as user-requested stop

            # Create stop flag file for graceful shutdown (works on Windows)
            stop_flag_file = Path(self.output_dir) / ".stop_training"
            try:
                stop_flag_file.touch()
                print(f"[Training] Created stop flag file: {stop_flag_file}")
            except Exception as e:
                print(f"[Training] WARNING: Failed to create stop flag file: {e}")

            # Wait for graceful shutdown (up to 120 seconds to allow checkpoint save)
            # Checkpoint save can take 60+ seconds for large models (12GB+ safetensors + optimizer state)
            print(f"[Training] Waiting for graceful shutdown (max 120 seconds)...")
            try:
                await asyncio.wait_for(self.process.wait(), timeout=120)
                print(f"[Training] Process terminated gracefully")
            except asyncio.TimeoutError:
                print(f"[Training] Graceful shutdown timeout, terminating process...")
                self.process.terminate()
                try:
                    await asyncio.wait_for(self.process.wait(), timeout=10)
                except asyncio.TimeoutError:
                    print(f"[Training] Process did not terminate, killing...")
                    self.process.kill()
                    await self.process.wait()

            self.is_running = False

    def get_status(self) -> Dict[str, Any]:
        """
        Get current training status.

        Returns:
            Dictionary with status information
        """
        return {
            "is_running": self.is_running,
            "current_step": self.current_step,
            "current_loss": self.current_loss,
            "current_lr": self.current_lr,
            "returncode": self.process.returncode if self.process else None,
        }


class TrainingProcessManager:
    """Manages multiple training processes."""

    def __init__(self):
        self.processes: Dict[int, TrainingProcess] = {}

    def create_process(
        self,
        run_id: int,
        config_path: str,
        output_dir: str,
        venv_python: str = None,
    ) -> TrainingProcess:
        """
        Create and register a training process.

        Args:
            run_id: Training run ID
            config_path: Path to YAML config file
            output_dir: Output directory
            venv_python: Path to venv Python executable

        Returns:
            TrainingProcess instance
        """
        process = TrainingProcess(run_id, config_path, output_dir, venv_python)
        self.processes[run_id] = process
        return process

    def get_process(self, run_id: int) -> Optional[TrainingProcess]:
        """Get training process by run ID."""
        return self.processes.get(run_id)

    async def remove_process(self, run_id: int) -> None:
        """Remove training process from registry."""
        if run_id in self.processes:
            process = self.processes[run_id]
            if process.is_running:
                await process.stop()
            del self.processes[run_id]


# Global process manager
training_process_manager = TrainingProcessManager()
