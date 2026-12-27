"""When the policy looks, and which moment a plan belongs to. No ROS in here."""


class Schedule:
    """One trial. A step is 20 ms, the task has total steps, and a plan covers the next of them.

    lead: how many steps before the end of its plan the policy looks again.
    stamped: the robot is told how far the arms have come since the look, and leaves out that part of the new plan.
    """

    def __init__(self, start, lead, stamped, total=400):
        self.lead, self.stamped, self.total = lead, stamped, total
        self.done, self.first, self.length, self.next = 0, start, 0, start

    def plan(self, seen, now, size):
        """A plan of size steps comes from a look at step seen and is ready at step now.
        Returns how many of its steps belong to the task, and the step to which its first one belongs or None for now."""
        end = self.first+self.length                                # the arms stand still after the end of the old plan
        self.done += max(0, min(seen, end)-self.first)
        moved = max(0, min(now, end)-seen) if self.stamped else 0
        self.first, self.length = now-moved, min(size, self.total-self.done)
        self.next = None if self.done+self.length >= self.total else self.first+self.length-self.lead
        return self.length, self.first if moved else None
