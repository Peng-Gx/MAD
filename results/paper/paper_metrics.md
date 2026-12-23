# Paper run metrics (parsed from copied test_result.txt)

D1 is in %, EPE in px. `best` = min-D1 epoch; `last` = final epoch.


## table2_kitti

| role | run | epochs | best epoch | best D1 | best EPE | last D1 | last EPE |
|---|---|---|---|---|---|---|---|
| psmnet_kitti12 | log_train_2026/2026-03-22_22-10-40 | 10 | 5 | 4.628 | 0.954 | 4.833 | 0.967 |
| psmnet_kitti15 | log_train_2026/2026-03-22_16-48-10 | 10 | 9 | 4.456 | 1.056 | 4.502 | 1.051 |
| gwcnet_kitti12 | log_train_2026/2026-03-22_15-17-39 | 20 | 8 | 3.789 | 0.867 | 3.969 | 0.881 |
| gwcnet_kitti15 | log_train_2026/2026-03-22_14-42-26 | 20 | 8 | 3.925 | 0.976 | 3.994 | 0.979 |
| acvnet_kitti12 | log_train_2026/2026-03-23_00-12-21 | 10 | 5 | 3.39 | 0.841 | 3.502 | 0.88 |
| acvnet_kitti15 | log_train_2026/2026-03-22_23-27-37 | 10 | 9 | 3.595 | 0.989 | 3.616 | 0.975 |
| cfnet_kitti12 | log_train_2026/2026-03-24_19-27-27 | 15 | 14 | 3.296 | 0.747 | 3.321 | 0.752 |
| cfnet_kitti15 | log_train_2026/2026-03-24_18-10-57 | 15 | 9 | 3.882 | 0.927 | 3.961 | 0.933 |
| coex_kitti12 | log_train_2026/2026-03-22_14-03-58 | 20 | 14 | 4.587 | 0.951 | 4.685 | 0.954 |
| coex_kitti15 | log_train_2026/2026-03-22_13-46-16 | 20 | 18 | 4.24 | 1.005 | 4.261 | 1.007 |

## table3_generalization

| role | run | epochs | best epoch | best D1 | best EPE | last D1 | last EPE |
|---|---|---|---|---|---|---|---|
| kitti_raw_baseline | log_train_2026/2026-04-14_15-20-38 | 10 | 1 | 5.088 | 1.12 | 7.013 | 1.308 |
| cityscapes_baseline | log_train_2026/2026-04-01_00-44-39 | 2 | 2 | 3.406 | 0.941 | 3.406 | 0.941 |
| drivingstereo_baseline | log_train_2026/2026-04-14_16-34-37 | 10 | 10 | 7.565 | 2.605 | 7.565 | 2.605 |
| kitti_raw_ours_a | log_train_2026/2026-04-01_16-49-28 | 2 | 1 | 4.137 | 0.991 | 4.224 | 0.998 |
| kitti_raw_ours_b | log_train_2026/2026-04-03_18-09-03 | 1 | 1 | 4.059 | 0.996 | 4.059 | 0.996 |
| cityscapes_ours | log_train_2026/2026-03-31_22-42-12 | 1 | 1 | 3.108 | 0.983 | 3.108 | 0.983 |
| drivingstereo_ours | log_train_2026/2026-04-14_16-40-41 | 10 | 2 | 2.345 | 1.214 | 2.445 | 1.292 |
| test_kitti_raw_pretrained | log_test_2026/2026-03-23_18-58-16 | 1 | 0 | 12.829 | 2.242 | 12.829 | 2.242 |
| test_cityscapes_pretrained | log_test_2026/2026-04-14_16-54-42 | 1 | 0 | 11.119 | 3.065 | 11.119 | 3.065 |
| test_drivingstereo_pretrained | log_test_2026/2026-04-14_19-48-12 | 1 | 0 | 44.075 | 14.383 | 44.075 | 14.383 |
| test_kitti_raw_ours | log_test_2026/2026-04-01_17-22-36 | 1 | 0 | 4.137 | 0.991 | 4.137 | 0.991 |
| test_cityscapes_baseline | log_test_2026/2026-04-14_17-08-04 | 1 | 0 | 2.526 | 0.78 | 2.526 | 0.78 |
| test_cityscapes_ours | log_test_2026/2026-04-14_17-07-32 | 1 | 0 | 2.467 | 0.833 | 2.467 | 0.833 |
| test_drivingstereo_baseline | log_test_2026/2026-04-14_19-57-22 | 1 | 0 | 9.67 | 2.809 | 9.67 | 2.809 |
| test_drivingstereo_ours | log_test_2026/2026-04-14_20-25-28 | 1 | 0 | 3.03 | 1.288 | 3.03 | 1.288 |

## table4_weather

| role | run | epochs | best epoch | best D1 | best EPE | last D1 | last EPE |
|---|---|---|---|---|---|---|---|
| sunny_baseline | log_train_2026/2026-04-14_20-52-57 | 10 | 2 | 9.526 | 2.856 | 11.227 | 3.142 |
| cloudy_baseline | log_train_2026/2026-04-14_20-58-41 | 10 | 2 | 7.634 | 2.523 | 10.024 | 2.838 |
| foggy_baseline | log_train_2026/2026-04-14_21-20-03 | 10 | 10 | 12.505 | 2.504 | 12.505 | 2.504 |
| rainy_baseline | log_train_2026/2026-04-14_21-22-00 | 10 | 3 | 22.103 | 4.131 | 25.948 | 4.625 |
| sunny_ours | log_train_2026/2026-04-03_20-08-11 | 20 | 13 | 2.81 | 1.22 | 4.087 | 1.416 |
| cloudy_ours | log_train_2026/2026-04-03_20-40-19 | 20 | 5 | 2.456 | 1.197 | 2.659 | 1.262 |
| foggy_ours | log_train_2026/2026-04-03_20-31-18 | 20 | 6 | 6.064 | 1.472 | 7.347 | 1.699 |
| rainy_ours | log_train_2026/2026-04-03_20-38-47 | 20 | 2 | 8.308 | 1.847 | 10.246 | 2.024 |
| test_sunny_pretrained | log_test_2026/2026-04-14_17-10-04 | 1 | 0 | 36.148 | 7.995 | 36.148 | 7.995 |
| test_cloudy_pretrained | log_test_2026/2026-04-14_17-12-07 | 1 | 0 | 34.222 | 8.189 | 34.222 | 8.189 |
| test_foggy_pretrained | log_test_2026/2026-04-14_17-13-11 | 1 | 0 | 60.778 | 20.349 | 60.778 | 20.349 |
| test_rainy_pretrained | log_test_2026/2026-04-14_17-22-17 | 1 | 0 | 77.715 | 41.796 | 77.715 | 41.796 |

## table5_crossdomain

| role | run | epochs | best epoch | best D1 | best EPE | last D1 | last EPE |
|---|---|---|---|---|---|---|---|
| kitti_raw_ours_a | log_train_2026/2026-04-01_16-49-28 | 2 | 1 | 4.137 | 0.991 | 4.224 | 0.998 |
| kitti_raw_ours_b | log_train_2026/2026-04-03_18-09-03 | 1 | 1 | 4.059 | 0.996 | 4.059 | 0.996 |
| cityscapes_ours | log_train_2026/2026-03-31_22-42-12 | 1 | 1 | 3.108 | 0.983 | 3.108 | 0.983 |
| drivingstereo_ours | log_train_2026/2026-04-14_16-40-41 | 10 | 2 | 2.345 | 1.214 | 2.445 | 1.292 |
| test_kitti_to_cityscapes | log_test_2026/2026-04-15_02-10-17 | 1 | 0 | 2.638 | 0.873 | 2.638 | 0.873 |
| test_kitti_to_drivingstereo | log_test_2026/2026-04-15_02-05-20 | 1 | 0 | 5.954 | 1.619 | 5.954 | 1.619 |
| test_cityscapes_to_kitti | log_test_2026/2026-04-15_02-22-40 | 1 | 0 | 4.913 | 1.087 | 4.913 | 1.087 |
| test_cityscapes_to_drivingstereo | log_test_2026/2026-04-15_02-08-10 | 1 | 0 | 6.127 | 1.755 | 6.127 | 1.755 |
| test_drivingstereo_to_kitti | log_test_2026/2026-04-15_02-25-46 | 1 | 0 | 5.453 | 1.149 | 5.453 | 1.149 |
| test_drivingstereo_to_cityscapes | log_test_2026/2026-04-15_02-27-23 | 1 | 0 | 2.531 | 0.898 | 2.531 | 0.898 |

## table6_ablation

| role | run | epochs | best epoch | best D1 | best EPE | last D1 | last EPE |
|---|---|---|---|---|---|---|---|
| psmnet_baseline | log_train_2026/2026-03-23_20-37-23 | 10 | 2 | 5.547 | 1.213 | 6.936 | 1.254 |
| psmnet_mask | log_train_2026/2026-03-22_16-09-02 | 10 | 9 | 4.69 | 1.068 | 4.758 | 1.063 |
| psmnet_single | log_train_2026/2026-03-24_17-04-36 | 10 | 9 | 4.52 | 1.039 | 4.679 | 1.068 |
| psmnet_dual | log_train_2026/2026-03-22_16-48-10 | 10 | 9 | 4.456 | 1.056 | 4.502 | 1.051 |
| gwcnet_baseline | log_train_2026/2026-03-23_20-45-36 | 10 | 2 | 5.125 | 1.087 | 6.98 | 1.26 |
| gwcnet_mask | log_train_2026/2026-03-22_14-34-37 | 10 | 3 | 4.128 | 1.024 | 4.441 | 0.997 |
| gwcnet_single | log_train_2026/2026-03-24_17-05-56 | 20 | 9 | 3.937 | 1.008 | 4.082 | 1.005 |
| gwcnet_dual | log_train_2026/2026-03-22_14-42-26 | 20 | 8 | 3.925 | 0.976 | 3.994 | 0.979 |
| acvnet_baseline | log_train_2026/2026-03-23_21-05-53 | 10 | 2 | 4.502 | 1.057 | 6.295 | 1.203 |
| acvnet_mask | log_train_2026/2026-03-22_22-59-23 | 10 | 2 | 3.703 | 0.982 | 3.798 | 0.962 |
| acvnet_single | log_train_2026/2026-03-24_17-02-19 | 10 | 9 | 3.533 | 0.972 | 3.662 | 0.98 |
| acvnet_dual | log_train_2026/2026-03-22_23-27-37 | 10 | 9 | 3.595 | 0.989 | 3.616 | 0.975 |
| coex_baseline | log_train_2026/2026-03-23_21-00-06 | 11 | 2 | 5.13 | 1.198 | 6.139 | 1.198 |
| coex_mask | log_train_2026/2026-03-22_02-03-46 | 16 | 3 | 4.422 | 0.999 | 5.135 | 1.051 |
| coex_single | log_train_2026/2026-03-24_16-49-42 | 10 | 8 | 4.382 | 1.022 | 4.399 | 1.011 |
| coex_dual | log_train_2026/2026-03-22_13-46-16 | 20 | 18 | 4.24 | 1.005 | 4.261 | 1.007 |
| cfnet_baseline | log_train_2026/2026-03-24_19-55-26 | 10 | 2 | 4.275 | 0.957 | 5.818 | 1.123 |
| cfnet_mask | log_train_2026/2026-03-24_17-54-33 | 10 | 3 | 4.17 | 0.958 | 4.282 | 0.957 |
| cfnet_single | log_train_2026/2026-03-24_20-05-28 | 15 | 8 | 3.983 | 0.935 | 4.108 | 0.942 |
| cfnet_dual | log_train_2026/2026-03-24_18-10-57 | 15 | 9 | 3.882 | 0.927 | 3.961 | 0.933 |

## fig2_pretrained_vs_ft

| role | run | epochs | best epoch | best D1 | best EPE | last D1 | last EPE |
|---|---|---|---|---|---|---|---|
| psmnet_pretrained | log_test_2026/2026-01-09_17-36-25 | 1 | 0 | 27.104 | 3.547 | 27.104 | 3.547 |
| psmnet_ft | log_test_2026/2026-01-09_17-41-09 | 1 | 0 | 5.007 | 1.001 | 5.007 | 1.001 |
| cfnet_pretrained | log_test_2026/2026-01-10_15-14-22 | 1 | 0 | 4.928 | 1.224 | 4.928 | 1.224 |
| cfnet_ft | log_test_2026/2026-01-10_15-18-49 | 1 | 0 | 4.286 | 0.94 | 4.286 | 0.94 |
| acvnet_pretrained | log_test_2026/2026-01-10_15-48-25 | 1 | 0 | 10.215 | 1.815 | 10.215 | 1.815 |
| acvnet_ft | log_test_2026/2026-01-10_15-51-13 | 1 | 0 | 3.979 | 0.955 | 3.979 | 0.955 |

## fig5_vis_weather

| role | run | epochs | best epoch | best D1 | best EPE | last D1 | last EPE |
|---|---|---|---|---|---|---|---|
| sunny_pretrained | log_test_2026/sunny/2026-04-15_16-24-32 | 1 | 0 | 35.787 | 8.556 | 35.787 | 8.556 |
| sunny_baseline | log_test_2026/sunny/2026-04-15_16-25-40 | 1 | 0 | 10.516 | 3.099 | 10.516 | 3.099 |
| sunny_ours | log_test_2026/sunny/2026-04-15_16-26-37 | 1 | 0 | 3.118 | 1.255 | 3.118 | 1.255 |
| cloudy_pretrained | log_test_2026/cloudy/2026-04-15_16-27-44 | 1 | 0 | 30.999 | 6.777 | 30.999 | 6.777 |
| cloudy_baseline | log_test_2026/cloudy/2026-04-15_16-28-56 | 1 | 0 | 7.183 | 2.294 | 7.183 | 2.294 |
| cloudy_ours | log_test_2026/cloudy/2026-04-15_16-29-47 | 1 | 0 | 2.011 | 1.045 | 2.011 | 1.045 |
| foggy_pretrained | log_test_2026/foggy/2026-04-15_16-30-47 | 1 | 0 | 62.754 | 22.055 | 62.754 | 22.055 |
| foggy_baseline | log_test_2026/foggy/2026-04-15_16-31-34 | 1 | 0 | 12.772 | 2.528 | 12.772 | 2.528 |
| foggy_ours | log_test_2026/foggy/2026-04-15_16-32-19 | 1 | 0 | 7.527 | 2.023 | 7.527 | 2.023 |
| rainy_pretrained | log_test_2026/rainy/2026-04-15_16-33-05 | 1 | 0 | 77.188 | 40.184 | 77.188 | 40.184 |
| rainy_baseline | log_test_2026/rainy/2026-04-15_16-33-50 | 1 | 0 | 22.649 | 3.843 | 22.649 | 3.843 |
| rainy_ours | log_test_2026/rainy/2026-04-15_16-34-36 | 1 | 0 | 8.366 | 1.807 | 8.366 | 1.807 |

## fig6_vis_ablation

| role | run | epochs | best epoch | best D1 | best EPE | last D1 | last EPE |
|---|---|---|---|---|---|---|---|
| pretrained | log_test_2026/Ablation/2026-04-15_19-19-41 | 1 | 0 | 12.219 | 3.071 | 12.219 | 3.071 |
| baseline | log_test_2026/Ablation/2026-04-15_19-21-59 | 1 | 0 | 3.406 | 0.941 | 3.406 | 0.941 |
| mask | log_test_2026/Ablation/2026-04-15_19-23-24 | 1 | 0 | 3.004 | 0.959 | 3.004 | 0.959 |
| single | log_test_2026/Ablation/2026-04-15_19-24-44 | 1 | 0 | 3.108 | 0.983 | 3.108 | 0.983 |
