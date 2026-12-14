# Licenses of the bundled models

The original source code and the stroke classifier in this repository are under the [MIT License](LICENSE). The package and the browser demo also include models made by others, which keep their own licenses. All of them are in `tennis_shot_classifier/assets/`.

| File | Model | License |
| --- | --- | --- |
| `pose.onnx`, `pose-strip.onnx` | [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26s-pose | [AGPL-3.0](LICENSES/AGPL-3.0.txt) |
| `racket.onnx` | [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26n-seg | [AGPL-3.0](LICENSES/AGPL-3.0.txt) |
| `grid.onnx` | [GridTrackNet](https://github.com/VKorpelshoek/GridTrackNet) | MIT, below |
| `classifier.onnx` | Stroke GRU, from this project | [MIT](LICENSE) |

The third-party models were converted to ONNX and were not retrained.

## If you build on this project

The AGPL allows commercial use. It also requires you to offer your source code under the AGPL when you distribute software based on AGPL-covered work, or let people use a modified version over a network. If that does not suit your project, Ultralytics sells a [commercial license](https://www.ultralytics.com/license), or you can replace the pose and racket models. This is a summary, not legal advice.

## Ultralytics YOLO26

Copyright Ultralytics. Source code: <https://github.com/ultralytics/ultralytics>. The ONNX files were made with that project's exporter. The full license text is in [LICENSES/AGPL-3.0.txt](LICENSES/AGPL-3.0.txt).

## GridTrackNet

Converted from `model_weights.h5` at commit [`0764162`](https://github.com/VKorpelshoek/GridTrackNet/tree/0764162b73fb64d440fd9e6c363d592965400799).

```text
MIT License

Copyright (c) 2023 Vincent Korpelshoek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
