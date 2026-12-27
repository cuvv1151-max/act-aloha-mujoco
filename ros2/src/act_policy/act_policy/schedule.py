"""When the policy looks, and how its new plan takes over from the old one. No ROS in here."""


class Schedule:
    """One trial. A step is 20 ms, the task has total steps, and a plan covers the next of them.

    lead: how many steps before the end of its plan the policy looks again.
    stamped: the steps that the arms make between the look and the new plan are left out of it.
    """

    def __init__(self, start, lead, stamped, total=400):
        self.lead, self.stamped, self.total = lead, stamped, total
        self.done, self.first, self.length, self.next = 0, start, 0, start

    def plan(self, seen, now, size):
        """A plan of size steps comes from a look at step seen and is ready at step now. Returns the part of it to send,
        and the step to which the first of its steps belongs, or None to start that part on arrival."""
        end = self.first+self.length                                # here the arms stand still
        self.done += max(0, min(seen, end)-self.first)
        length, moved = min(size, self.total-self.done), max(0, end-seen) if self.stamped else 0
        moving = moved > 0 and now < end
        self.first, self.length = seen if moving else now-moved, length
        self.next = None if self.done+length >= self.total else self.first+length-self.lead
        # The arms still move: the robot knows best how far they have come, so it gets the whole plan with its time stamp.
        return (slice(0, length), seen) if moving else (slice(moved, length), None)
