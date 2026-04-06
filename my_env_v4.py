from pydantic import BaseModel
from typing import List
import random


# -----------------------------
# Patient Model
# -----------------------------
class Patient(BaseModel):
    id: int
    severity: int  # 1 (low) to 10 (critical)
    wait_time: int


# -----------------------------
# Observation (what agent sees)
# -----------------------------
class Observation(BaseModel):
    patients: List[Patient]
    available_doctors: int


# -----------------------------
# Action (what agent does)
# -----------------------------
class MyEnvV4Action(BaseModel):
    patient_id: int


# -----------------------------
# Environment
# -----------------------------
class MyEnvV4Env:

    def __init__(self):
        self.patients = []
        self.available_doctors = 1
        self.done = False

    def state(self):
        return {
            "patients": self.patients,
            "available_doctors": self.available_doctors
        }

    # Reset environment
    async def reset(self, task="easy"):

        self.done = False

        # ✅ EASY = FIXED (for consistent grading)
        if task == "easy":
            self.patients = [
                Patient(id=1, severity=9, wait_time=0),
                Patient(id=2, severity=3, wait_time=0),
            ]
            self.available_doctors = 1

        # 🔥 MEDIUM 
        elif task == "medium":
            self.patients = [
                Patient(id=i, severity=random.randint(1, 10), wait_time=0)
                for i in range(1, 6)
            ]
            self.available_doctors = 2

        # 🔥 HARD 
        elif task == "hard":
            self.patients = [
                Patient(
                    id=i,
                    severity=random.randint(1, 10),
                    wait_time=random.randint(0, 3)
                )
                for i in range(1, 11)
            ]
            self.available_doctors = 2

        else:
            raise ValueError("Invalid task")

        return {
            "observation": Observation(
                patients=self.patients,
                available_doctors=self.available_doctors
            ),
            "reward": 0.0,
            "done": False
        }

    # Step function
    async def step(self, action: MyEnvV4Action):

        reward = 0

        # Find selected patient
        patient = next((p for p in self.patients if p.id == action.patient_id), None)

        if patient:
            # Reward for treating severe patients
            reward += patient.severity * 0.2

            # Penalty for waiting
            reward -= patient.wait_time * 0.1

            # Bonus for critical cases
            if patient.severity >= 8:
                reward += 1

            # Remove treated patient
            self.patients.remove(patient)
        else:
            reward -= 1  # invalid action

        # Increase waiting time for remaining patients
        for p in self.patients:
            p.wait_time += 1

        # End condition
        if len(self.patients) == 0:
            self.done = True

        return {
            "observation": Observation(
                patients=self.patients,
                available_doctors=self.available_doctors
            ),
            "reward": reward,
            "done": self.done
        }

    # Safe for validator
    async def close(self):
        pass