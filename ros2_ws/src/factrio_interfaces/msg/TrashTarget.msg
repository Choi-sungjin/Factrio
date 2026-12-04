# One floor-trash candidate from the depth search (trash_search_node). The class is unknown here:
# GPT/VLA judge it after the robot has approached (look pose).
int32 id
string status                    # candidate | approaching | picked | failed | skipped | gone
geometry_msgs/Point position     # map frame, m: centre of the footprint on the floor (z = 0)
float64 height_m                 # top above the fitted floor plane (95th percentile)
float64 length_m                 # footprint long side (min-area rectangle), m
float64 width_m                  # footprint short side, m
float64 yaw_rad                  # footprint long side direction in the map frame, rad in (-pi/2, pi/2] (axis: +/- pi same)
int32 n_obs                      # captures it was detected in
int32 n_pts                      # depth points (sum over captures)
float64 range_m                  # camera -> object distance of the closest observation, m
string[] seen_in                 # capture labels (e.g. v1_03)
