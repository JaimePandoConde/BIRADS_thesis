import torch


class ConsecutiveScheduler:
    def __init__(self, optimizer, schedulers, milestones):
        self.optimizer = optimizer
        self.schedulers = schedulers
        self.milestones = milestones
        self.current_epoch = 0
        self.current_idx = 0

    def step(self, metrics=None):
        self.current_idx = sum(self.current_epoch >= m for m in self.milestones)
        self.current_idx = min(self.current_idx, len(self.schedulers) - 1)

        active_scheduler = self.schedulers[self.current_idx]
        
        if isinstance(active_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            active_scheduler.step(metrics if metrics is not None else 0.0)
        else:
            active_scheduler.step()
            
        self.current_epoch += 1

    def state_dict(self):
        return {
            "current_epoch": self.current_epoch,
            "current_idx": self.current_idx,
            "schedulers": [s.state_dict() for s in self.schedulers]
        }

    def load_state_dict(self, state_dict):
        self.current_epoch = state_dict["current_epoch"]
        self.current_idx = state_dict["current_idx"]
        for s, s_state in zip(self.schedulers, state_dict["schedulers"]):
            s.load_state_dict(s_state)