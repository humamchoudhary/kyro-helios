from time import sleep
from dvclive import Live

with Live(save_dvc_exp=True) as live:
    for i in range(10):
        live.log_metric("Loop", i)
        # sleep(1)
        live.next_step()
