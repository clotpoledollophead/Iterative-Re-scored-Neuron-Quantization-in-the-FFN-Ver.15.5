import matplotlib.pyplot as plt
import os
import numpy as np

def draw_loss(task_name, loss_curve, output_dir):
    # print(loss_curve)
    plt.cla()
    plt.plot(list(range(len(loss_curve))), loss_curve, color='green', label="loss")
    plt.legend()
    plt.savefig(os.path.join(output_dir, f"{task_name.split('/')[-1]}_loss_curve.png"))
