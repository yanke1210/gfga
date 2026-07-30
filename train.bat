@echo off

echo ==================================
echo Start Experiment 1
echo ==================================

python train_gfga.py --config_file=./configs/coco_gfga_config.json --dataset_root=D:\datasets\

if errorlevel 1 goto error


echo ==================================
echo Start Experiment 2
echo ==================================

python train_gfga.py --config_file=./configs/flickr30k_gfga_wo_dustbin_config.json --dataset_root=D:\datasets\

if errorlevel 1 goto error

echo ==================================
echo Start Experiment 3
echo ==================================

python train_gfga.py --config_file=./configs/coco_gfga_config.json --dataset_root=D:\datasets\

if errorlevel 1 goto error


echo ==================================
echo All Finished!
echo ==================================
pause
exit /b

:error
echo ==================================
echo Experiment Failed!
echo ==================================
pause