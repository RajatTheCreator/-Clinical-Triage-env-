import asyncio
import random
import os
from typing import List, Optional
from openai import OpenAI

import os
from openai import OpenAI

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")

client = None
if HF_TOKEN:
    client = OpenAI(
        base_url=API_BASE_URL,
        api_key=HF_TOKEN
    )

from my_env_v4 import MyEnvV4Action, MyEnvV4Env
from grader import grade_easy, grade_medium, grade_hard


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


async def main():
    env = MyEnvV4Env()

    rewards = []
    steps_taken = 0
    history = []

    task_name = "easy"  # Change to "easy", "medium", or "hard" as needed

    log_start(task=task_name, env="my_env_v4", model=os.getenv("MODEL_NAME"))

    result = await env.reset(task=task_name)

    for step in range(1, 10):
        if result["done"]:
            break

        patients = result["observation"].patients

        if patients:
            patient = max(patients, key=lambda p: p.severity)
            action = MyEnvV4Action(patient_id=patient.id)
        else:
            action = MyEnvV4Action(patient_id=1)

        history.append({
            "patients": patients,
            "action": action.patient_id,
            "reward": 0
        })

        try:
            result = await env.step(action)
            reward = result["reward"]
            done = result["done"]
            error = None
        except Exception as e:
            reward = 0.0
            done = True
            error = str(e)

        history[-1]["reward"] = reward

        rewards.append(reward)
        steps_taken = step

        log_step(step, str(action), reward, done, error)

        if done:
            break

    total_reward = sum(rewards)
    score = max(0.0, min(1.0, total_reward / 10))
    success = score > 0

    log_end(success, steps_taken, score, rewards)


if __name__ == "__main__":
    asyncio.run(main())