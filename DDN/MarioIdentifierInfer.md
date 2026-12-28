I want an infer python script to use a model weight to infer whether a given image is/not an image containing Mario.

It should be able to:

(1): Take a model weights pass as the model weights input. By default, it should just use the 'marioc_current.pth'.
(2): Take an image path as image input. The script should be responsible for possible resizing and encoding.
(3): Print whether the given image is Mario or not.