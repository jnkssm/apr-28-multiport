#!/usr/bin/env python3
"""
Launch multiple Ollama instances for dedicated agent LLM access.

Usage:
    python launch_ollama_instances.py --num-agents 10 --base-port 11434

This script will start N Ollama instances on ports base_port to base_port+N-1.
"""

import subprocess
import time
import os
import sys
import argparse
import signal
import psutil
from typing import List

def find_ollama() -> str:
    """Find ollama executable path."""
    import shutil
    return shutil.which('ollama') or '/usr/local/bin/ollama'

def start_instance(port: int, model_dir: str, num_parallel: int = 2) -> subprocess.Popen:
    """Start a single Ollama instance."""
    env = os.environ.copy()
    env.update({
        'OLLAMA_HOST': f'0.0.0.0:{port}',
        'OLLAMA_MODELS': model_dir,
        'OLLAMA_NUM_PARALLEL': str(num_parallel),
        'OLLAMA_FLASH_ATTENTION': '1',
        'OLLAMA_KEEP_ALIVE': '24h',
    })
    
    return subprocess.Popen(
        ['ollama', 'serve'],
        env=env,
        stdout=open(f'ollama_{port}.log', 'w'),
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid if hasattr(os, 'setsid') else None
    )

def pull_model(port: int, model: str) -> bool:
    """Pull model into specific instance."""
    import requests
    try:
        print(f"  Pulling {model} into port {port}...")
        response = requests.post(
            f"http://localhost:{port}/api/pull",
            json={"name": model},
            timeout=300
        )
        return response.status_code == 200
    except Exception as e:
        print(f"  Failed to pull model on port {port}: {e}")
        return False

def stop_all(processes: List[subprocess.Popen]):
    """Stop all running instances."""
    print("\nStopping all instances...")
    for proc in processes:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.terminate()
            proc.wait(timeout=5)
        except:
            try:
                proc.kill()
            except:
                pass
    print("All instances stopped.")

def main():
    parser = argparse.ArgumentParser(description='Launch multiple Ollama instances')
    parser.add_argument('--num-agents', type=int, default=10,
                        help='Number of Ollama instances to start')
    parser.add_argument('--base-port', type=int, default=11434,
                        help='Base port number (instances will use base_port to base_port+num_agents-1)')
    parser.add_argument('--model', type=str, default='llama3',
                        help='Model to pull into each instance')
    parser.add_argument('--num-parallel', type=int, default=2,
                        help='Number of parallel requests per instance')
    parser.add_argument('--no-pull', action='store_true',
                        help='Skip pulling models (assume already pulled)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print(f"Launching {args.num_agents} Ollama Instances")
    print("=" * 60)
    print(f"Port range: {args.base_port} - {args.base_port + args.num_agents - 1}")
    print(f"Model: {args.model}")
    print(f"Parallel per instance: {args.num_parallel}")
    print("=" * 60)
    
    processes = []
    
    try:
        for i in range(args.num_agents):
            port = args.base_port + i
            model_dir = f"./ollama_models/agent_{i}"
            print(f"\n[{i+1}/{args.num_agents}] Starting instance on port {port}...")
            
            # Create model directory
            os.makedirs(model_dir, exist_ok=True)
            
            # Start instance
            proc = start_instance(port, model_dir, args.num_parallel)
            processes.append(proc)
            
            # Wait for instance to be ready
            time.sleep(3)
            
            # Pull model if requested
            if not args.no_pull:
                if pull_model(port, args.model):
                    print(f"  ✓ Model ready on port {port}")
                else:
                    print(f"  ✗ Model pull failed on port {port}")
            
            print(f"  ✓ Instance {port} running (PID: {proc.pid})")
        
        print("\n" + "=" * 60)
        print("All Ollama instances are running!")
        print("=" * 60)
        print("\nTo stop all instances, press Ctrl+C\n")
        
        # Keep running until interrupted
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n\nShutting down...")
    finally:
        stop_all(processes)

if __name__ == '__main__':
    main()