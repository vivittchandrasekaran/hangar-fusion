# Hardware, datasheets, models and price sources

| Product | Role | Datasheet | 3D model in viewer | Price source |
|---|---|---|---|---|
| TI IWR6843ISK (×2) | Fixed radar discovery | https://www.ti.com/tool/IWR6843ISK | Official TI STEP (SWRR164, PROC073D) | Mouser $214.20, TI $175, DigiKey $242.55 |
| Clearpath Jackal | Ground robot | https://clearpathrobotics.com/jackal-small-unmanned-ground-vehicle/ | jackal_description meshes (BSD-3) | Aggregators $11,750–$20,000 (quote) |
| Livox Mid-360 | Rover LiDAR | https://www.livoxtech.com/mid-360/specs | Community mesh (MIT) | DJI store $979 |
| Intel RealSense D455 (×2) | Rover and drone depth | https://www.intelrealsense.com/depth-camera-d455/ | realsense2_description (Apache-2.0) | Robotics Center $500, CDW $764.99 |
| Holybro X500 V2 + Pixhawk 6C | Drone | https://docs.holybro.com/drone-development-kit/px4-development-kit-x500v2 | PX4-gazebo-models x500 (BSD-3) | Holybro $609 |
| Qorvo DWM3001CDK (×5) | UWB anchors and tag | https://www.qorvo.com/products/p/DWM3001CDK | Reconstructed (no CAD published) | DigiKey / Qorvo $29.50 |
| Zivid 2+ LR110 | Precision scanner on crane head | https://www.zivid.com/zivid-2-plus-lr110 | zivid_description (BSD-3) | EUR 12,500 sister-model list via sample BOM |
| SICK DL100 Pro (×2) | Bridge and trolley position | https://www.sick.com/us/en/catalog/products/distance-sensors/long-range-distance-sensors/dl100-pro/c/g176271 | Reconstructed from datasheet dimensions (69.4 x 82.5 x 100.2 mm), on bridge and trolley | RS EUR 3,652 via sample BOM |
| SICK AFM60 | Hoist encoder | https://www.sick.com/us/en/catalog/products/motion-control-sensors/absolute-encoders/afm60/c/g245600 | Reconstructed (60 mm servo flange class), on trolley | Estimate |
| Movella MTi-630R | Head attitude | https://www.movella.com/products/sensor-modules/xsens-mti-600-series | Reconstructed from 56.5 x 40.9 x 24.75 mm, inside head frame | SparkFun $1,989.95 |

Asset provenance is in `assets/asset_sources.json`. `scripts/prepare_assets.py` converts the source meshes to GLB in `webapp/static/models/`.
