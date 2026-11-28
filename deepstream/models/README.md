# Models directory

The DeepStream pipeline expects model files here. Nothing is committed —
download/build them following the steps in the project README.

| File | Purpose | Source |
|---|---|---|
| `TrafficCamNet/*.onnx` / `*.engine` | Primary vehicle detector | DeepStream sample models (see README) |
| `libnvds_infercustomparser_TrafficCamNet.so` | TrafficCamNet output parser | DeepStream SDK samples |
| `color_classifier.onnx` + `*_engine` | Secondary color classifier | Train with `train_color_classifier.py`, then `trtexec` |
| `classifier_model.engine`, `classifier_list.txt.batched` | NvDCF tracker ReID/classifier | DeepStream SDK tracker sample |
