# trash_search_node output. label = capture label for per-capture detections (~/detections, ids = -1),
# "registry" for the merged target list (~/targets).
std_msgs/Header header           # frame_id map; stamp = frame stamp (detections) / update time (registry)
string label
TrashTarget[] targets
