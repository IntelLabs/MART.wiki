Using the `PyTorch` and `PyTorch Lightning` tools are a good way to find and understand possible bottlenecks in your MART's experiment training and test processes. MART has available the following profilers:

* Simple profiler.
* Advanced profiler.
* PyTorch profiler.

In general, to use one of those profilers, you need to set the **profiler** as the **debug** options in your MART command:

```console
python -m mart experiment=COCO_TorchvisionFasterRCNN_Adv debug=profiler
```

## Simple profiler

It is used to just profile standard actions. The output that this profiler generated looks like:

```
--------------------------------------------------------------------------------------------------------------------------------------------------
|  Action                                            |  Mean duration (s)	|  Num calls      	|  Total time (s) 	|  Percentage %  |
--------------------------------------------------------------------------------------------------------------------------------------------------
|  Total                                             |  -              	        |  225            	|  80.033         	|  100 %         |
--------------------------------------------------------------------------------------------------------------------------------------------------
|  run_training_epoch                                |  79.879         	        |  1              	|  79.879         	|  99.808        |
|  run_training_batch                                |  29.716         	        |  2              	|  59.432         	|  74.26         |
|  [LightningModule]LitModular.optimizer_step        |  29.714         	        |  2              	|  59.427         	|  74.254        |
|  [Strategy]SingleDeviceStrategy.backward           |  17.531         	        |  2              	|  35.063         	|  43.811        |
|  [Strategy]SingleDeviceStrategy.training_step      |  12.141         	        |  2              	|  24.282         	|  30.34         |
|  [Strategy]SingleDeviceStrategy.validation_step    |  9.9916         	        |  2              	|  19.983         	|  24.969        |
|  [LightningModule]LitModular.validation_epoch_end  |  0.13221        	        |  1              	|  0.13221        	|  0.1652        |
|  [LightningModule]LitModular.training_epoch_end    |  0.10188        	        |  1              	|  0.10188        	|  0.1273        |
|  [LightningModule]LitModular.configure_optimizers  |  0.014653       	        |  1              	|  0.014653       	|  0.018309      |
|  [LightningModule]LitModular.optimizer_zero_grad   |  0.0041084      	        |  2              	|  0.0082167      	|  0.010267      |
|  [Callback]ModelSummary.on_fit_start               |  0.0042709      	        |  1              	|  0.0042709      	|  0.0053365     |
```