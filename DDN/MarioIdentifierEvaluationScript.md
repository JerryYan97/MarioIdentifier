I want an evaluation script to do something that's similar to the evaluate function in the MarioCtraining.py, which can tell me the loss, precision and callback.

Besides, the I hope the script is able to tell me the false-negative and false-positive images path (relatively) in the dataset so that I know what is the next step that I need to do on the data collection side.

The script should be able to take a path of the macrioC model weights as the target for the evaluation. By default, it should use the marioc_current.pth if there is not a path provided.