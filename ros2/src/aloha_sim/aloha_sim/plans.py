"""Which action the arms carry out at which step. No ROS in here."""


class Plans:
    """Which action belongs to which step, when new trajectories arrive while an old one is carried out."""

    def __init__(self, rest):
        self.rest, self.found = rest, []

    def clear(self):
        self.found = []

    def add(self, first, actions, now):
        """The first of the actions belongs to step first, those before step now have gone by. False if none is left."""
        if first+len(actions) <= now:
            return False
        self.found = [*self.found[-1:], (first, actions)]           # the one before goes on until the new one begins
        return True

    def at(self, step):
        """(action, first step of its trajectory or -1). After the last action the arms hold it."""
        for first, actions in reversed(self.found):
            if step >= first:
                return actions[min(step-first, len(actions)-1)], first
        return self.rest, -1

    def finished(self, step):
        return not self.found or step >= self.found[-1][0]+len(self.found[-1][1])
