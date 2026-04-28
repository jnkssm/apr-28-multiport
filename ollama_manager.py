"""
Ollama Multi-Instance Manager

Handles starting, stopping, and health checking of multiple Ollama instances
for dedicated agent LLM access.
"""

import subprocess
import time
import requests
import threading
import psutil
from typing import Dict, List, Optional, Tuple
import os
import signal

class OllamaInstance:
    """Represents a single Ollama instance running on a specific port."""
    
    def __init__(self, port: int, agent_id: int = None, model_dir: str = None):
        self.port = port
        self.agent_id = agent_id
        self.model_dir = model_dir or f"./ollama_models/agent_{agent_id if agent_id else port}"
        self.process = None
        self.is_healthy = False
        self.last_health_check = 0
        self.request_count = 0
        self.error_count = 0
        self.url = f"http://localhost:{port}"
        
    def start(self, model: str = "llama3", num_parallel: int = 2) -> bool:
        """Start this Ollama instance."""
        try:
            # Create model directory if it doesn't exist
            os.makedirs(self.model_dir, exist_ok=True)
            
            # Environment variables for this instance
            env = os.environ.copy()
            env.update({
                'OLLAMA_HOST': f'0.0.0.0:{self.port}',
                'OLLAMA_MODELS': self.model_dir,
                'OLLAMA_NUM_PARALLEL': str(num_parallel),
                'OLLAMA_FLASH_ATTENTION': '1',
                'OLLAMA_KEEP_ALIVE': '24h',
            })
            
            # Start the process
            self.process = subprocess.Popen(
                ['ollama', 'serve'],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=os.setsid if hasattr(os, 'setsid') else None
            )
            
            # Wait for instance to be ready
            time.sleep(3)
            
            # Check if it's running and pull the model
            if self._check_health():
                self._pull_model(model)
                return True
            return False
            
        except Exception as e:
            print(f"Failed to start Ollama on port {self.port}: {e}")
            return False
    
    def _check_health(self) -> bool:
        """Check if this instance is responding."""
        try:
            response = requests.get(f"{self.url}/api/tags", timeout=5)
            self.is_healthy = response.status_code == 200
            self.last_health_check = time.time()
            return self.is_healthy
        except:
            self.is_healthy = False
            return False
    
    def _pull_model(self, model: str) -> bool:
        """Pull the specified model into this instance."""
        try:
            print(f"Pulling model '{model}' into instance on port {self.port}...")
            response = requests.post(
                f"{self.url}/api/pull",
                json={"name": model},
                timeout=300
            )
            return response.status_code == 200
        except Exception as e:
            print(f"Failed to pull model on port {self.port}: {e}")
            return False
    
    def call(self, prompt: str, model: str = "llama3", timeout: int = 120) -> Tuple[str, str]:
        """Send a prompt to this Ollama instance."""
        self.request_count += 1
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": 0.5, "num_predict": 80}
            }
            response = requests.post(
                f"{self.url}/api/generate",
                json=payload,
                stream=True,
                timeout=(10, timeout)
            )
            response.raise_for_status()
            
            # Parse streaming response
            raw_text = ""
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    import json
                    chunk = json.loads(line)
                    raw_text += chunk.get("response", "")
                    if chunk.get("done", False):
                        break
                except:
                    continue
            return raw_text.strip(), ""
            
        except Exception as e:
            self.error_count += 1
            return "", f"[Ollama port {self.port} error: {e}]"
    
    def stop(self):
        """Stop this Ollama instance."""
        if self.process:
            try:
                # Try graceful shutdown
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                self.process.terminate()
                self.process.wait(timeout=10)
            except:
                # Force kill if needed
                try:
                    self.process.kill()
                except:
                    pass
            self.process = None
            self.is_healthy = False
    
    def get_stats(self) -> dict:
        """Get statistics for this instance."""
        return {
            'port': self.port,
            'agent_id': self.agent_id,
            'is_healthy': self.is_healthy,
            'request_count': self.request_count,
            'error_count': self.error_count,
            'error_rate': self.error_count / max(1, self.request_count),
        }


class OllamaManager:
    """Manages multiple Ollama instances."""
    
    def __init__(self, base_port: int = 11434, auto_start: bool = True):
        self.base_port = base_port
        self.auto_start = auto_start
        self.instances: Dict[int, OllamaInstance] = {}
        self._health_thread = None
        self._running = False
        
    def initialize_agents(self, num_agents: int, model: str = "llama3", 
                          num_parallel: int = 2, use_llm: bool = True):
        """Initialize Ollama instances for agents."""
        if not use_llm:
            return
        
        print(f"\n{'='*60}")
        print(f"Starting {num_agents} dedicated Ollama instances...")
        print(f"{'='*60}")
        
        for i in range(num_agents):
            port = self.base_port + i
            instance = OllamaInstance(port=port, agent_id=i)
            
            if self.auto_start:
                print(f"Starting instance for Agent {i} on port {port}...")
                if instance.start(model=model, num_parallel=num_parallel):
                    self.instances[i] = instance
                    print(f"✓ Agent {i} ready on port {port}")
                else:
                    print(f"✗ Failed to start Agent {i} on port {port}")
                    # Fallback to shared instance for this agent
                    fallback_instance = OllamaInstance(port=self.base_port, agent_id=i)
                    self.instances[i] = fallback_instance
            else:
                # Assume instances are already running
                self.instances[i] = instance
        
        print(f"\n✓ {len(self.instances)}/{num_agents} Ollama instances running")
        print(f"{'='*60}\n")
        
        # Start health check thread
        self._start_health_check()
    
    def get_instance(self, agent_id: int) -> Optional[OllamaInstance]:
        """Get the Ollama instance for a specific agent."""
        if not self.instances:
            return None
        return self.instances.get(agent_id, self.instances.get(0))
    
    def call_ollama(self, agent_id: int, prompt: str, model: str = "llama3", 
                    timeout: int = 120) -> Tuple[str, str]:
        """Call Ollama for a specific agent using its dedicated instance."""
        instance = self.get_instance(agent_id)
        if instance:
            return instance.call(prompt, model, timeout)
        return "", "[No Ollama instance available]"
    
    def _start_health_check(self):
        """Start background health checking thread."""
        self._running = True
        self._health_thread = threading.Thread(target=self._health_check_loop, daemon=True)
        self._health_thread.start()
    
    def _health_check_loop(self):
        """Periodically check health of all instances."""
        while self._running:
            time.sleep(30)  # Check every 30 seconds
            for agent_id, instance in self.instances.items():
                if instance:
                    instance._check_health()
                    if not instance.is_healthy:
                        print(f"⚠️ Agent {agent_id}'s Ollama instance (port {instance.port}) is unhealthy")
                        # Attempt restart
                        if instance.process:
                            instance.stop()
                            time.sleep(2)
                            instance.start()
    
    def stop_all(self):
        """Stop all Ollama instances."""
        print("\nStopping all Ollama instances...")
        self._running = False
        for agent_id, instance in self.instances.items():
            if instance:
                instance.stop()
        print("All instances stopped.")
    
    def get_all_stats(self) -> dict:
        """Get statistics for all instances."""
        return {
            'total_instances': len(self.instances),
            'healthy_instances': sum(1 for i in self.instances.values() if i and i.is_healthy),
            'instances': [i.get_stats() for i in self.instances.values() if i],
        }
    
    def get_fallback_strategy(self) -> str:
        """Return a fallback strategy if Ollama instances fail."""
        return "FLIP 2-3 BITS"


# Global manager instance
_ollama_manager = None

def get_ollama_manager() -> OllamaManager:
    """Get or create the global Ollama manager."""
    global _ollama_manager
    if _ollama_manager is None:
        _ollama_manager = OllamaManager()
    return _ollama_manager