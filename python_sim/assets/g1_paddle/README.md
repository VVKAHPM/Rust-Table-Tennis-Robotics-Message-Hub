# G1 Paddle Extract

This folder contains the table-tennis paddle mesh extracted from:

- `g1_selfplay_share/assets/unitree_description/mjcf/g1_full_mesh_with_hand_tt.xml`
- `g1_selfplay_share/assets/unitree_description/meshes/g1/pingpang_Link.STL`

## What was extracted

- `pingpang_Link.STL`: the paddle mesh used by the G1 self-play MuJoCo demo.
- `g1_paddle.xml`: a minimal standalone MuJoCo asset that loads the paddle mesh as its own body.

## Original mounting transform in G1

Inside the original MJCF, the paddle is attached under `right_rubber_hand` with:

- `pos="0.14368 0.031938 0.092154"`
- `quat="0.2587740424 0.0058717277 -0.9656703484 -0.0219612407"`

That transform is the local offset from the hand body to the paddle body, not a world pose.

## Important note

This is not a standalone URDF from the source project. The original project stores the paddle as a mesh body inside a larger MJCF robot model. For this course project, using this extracted mesh plus a small MuJoCo XML is the simplest practical reuse path.
