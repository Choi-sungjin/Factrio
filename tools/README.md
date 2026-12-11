# tools

Offline C++ tools (rosbag2_cpp) run outside the mission graph.

- `recompute` (TODO, C++): replay a run's bag, recompute VLM decision / adapter accept-reject / completion from recorded raw outputs, diff against the original run.
- `metrics` (TODO, C++): read the run table (CSV) and compute VLM accuracy per scene type, autonomous success rate, cycle time, throughput, placement error.
