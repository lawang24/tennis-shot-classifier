# Architecture

A stroke classifier accepts one window of tracked features and returns a probability for each of its output classes. Each model family specifies the sampling rate, feature order, window length and output vocabulary. Classifier code operates on feature arrays. [Tennis RNN specification](../model/tennis_rnn/spec.json) · [Stroke GRU specification](../model/stroke_gru/spec.json)

The demo reads video frames, tracks the player and prepares the window that the chosen classifier expects. It attaches source times to the resulting probabilities. The event detector finds the highest probability in each run of confident predictions and keeps peaks separated by the configured minimum gap. The browser viewer displays the resulting events. The Python CLI runs the video pipeline locally. [Demo](../demo/) · [Event detection](../demo/events/)

Training uses labeled recordings and the shared demo feature extractors to build windows offline. Model evaluation can score those windows directly or run a complete video through the demo pipeline. Dated experiment notes identify the tested checkpoint, input data, and event settings. [Training](../model/training/README.md) · [Experiments](../model/experiments/README.md)

The Python CLI in [demo/cli.py](../demo/cli.py) calls `demo.pipeline.recognize_video`. Its video adapters share [demo/pipeline/](../demo/pipeline/) with the browser worker and decoder.
