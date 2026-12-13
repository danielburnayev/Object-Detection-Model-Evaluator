from ultralytics import RTDETR

if __name__ == '__main__':
    # Load best.pt (weights only, no optimizer state)
    model = RTDETR(r'best.pt')
    
    model.train(
        data='VisDrone.yaml',
        epochs=26,          # Remaining ~26 epochs (24 already done)
        batch=2,
        imgsz=640,
        workers=0,
        amp=False,
        project=r'C:\Users\nhiis\datasets\runs',
        name='rtdetr_visdrone_cont'
    )