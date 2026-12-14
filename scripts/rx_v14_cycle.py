"""Fixed CPU training action, explicitly invoked, unapproved and offline."""
import fcntl
from rx_v14_local import P,json,cycle
if __name__=='__main__':
    with (P/'cycle.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(cycle(),allow_nan=False))
