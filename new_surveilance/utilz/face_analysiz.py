from insightface.app import FaceAnalysis
from insightface.app.common import Face
import os
import shutil

class FaceAnalysiz(FaceAnalysis):
    def __init__(self, *args, **kwargs):
        # Corrected: Pass all arguments to the parent constructor
        super().__init__(*args, **kwargs)
        root = kwargs.get('root', '~/.insightface')
        name = kwargs.get('name', 'buffalo_sc')
        self.name = name
        self.root = root
        allowed_modules = kwargs.get('allowed_modules')
        if 'genderage' in allowed_modules and name=='buffalo_sc':
            self.ensure_model_exists(model_name='genderage')

    def ensure_model_exists(self, model_name='genderage', models_dir='models'):
        model_file = f"{model_name}.onnx"
        target_dir = os.path.join(self.root, models_dir)
        target_dir = os.path.expanduser(target_dir)
        target_path = os.path.join(target_dir, self.name)
        model_path = os.path.join(target_path, model_file)
        print(model_path)
        if os.path.exists(model_path):
            print(f"Model '{model_name}' already exists.")
            return True
        else:
            for root, dirs, files in os.walk(target_dir):
                if model_file in files:
                    source_path = os.path.join(root, model_file)
                    os.makedirs(target_path, exist_ok=True)
                    return True
                
    def detect_face(self, img, max_num=0):
        bboxes, kpss = self.det_model.detect(img,
                                             max_num=max_num,
                                             metric='default')
        if bboxes.shape[0] == 0:
            return []
        ret = []
        for i in range(bboxes.shape[0]):
            bbox = bboxes[i, 0:4]
            det_score = bboxes[i, 4]
            kps = None
            if kpss is not None:
                kps = kpss[i]
            face = Face(bbox=bbox, kps=kps, det_score=det_score)
            # for taskname, model in self.models.items():
            #     if taskname=='detection':
            #         continue
            #     model.get(img, face)
            ret.append(face)
        return ret
    
    def recognize_faces(self, img, max_num=0):
        pass # separate method for recognition if needed
    
# app = FaceAnalysiz()
# print(dir(app))