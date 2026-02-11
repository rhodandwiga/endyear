import unittest
from unittest.mock import patch, MagicMock
import app
import io
import json

class TestGeminiIntegration(unittest.TestCase):
    def setUp(self):
        self.app = app.app.test_client()
        self.app.testing = True

    @patch('app.food_model')
    @patch('google.generativeai.GenerativeModel.generate_content')
    def test_gemini_fuzzy_logic(self, mock_generate_content, mock_food_model):
        # 1. Mock Local Model (Low Confidence)
        mock_output = [[0.1] * 13] 
        mock_food_model.predict.return_value = mock_output

        # 2. Mock Gemini Response (Raw Text with JSON)
        mock_response = MagicMock()
        mock_json = {
            "food": "Mock Burger",
            "confidence": 0.95,
            "visual_size": "Medium",
            "density": "Average",
            "nutrition_per_100g": {
                "calories": 250,
                "protein": 15,
                "carbohydrates": 30,
                "fat": 10,
                "fiber": 2,
                "sugar": 1
            }
        }
        mock_response.text = json.dumps(mock_json)
        mock_generate_content.return_value = mock_response

        # 3. Mock Image
        with open('test_pil_ok.jpg', 'rb') as f:
            img_bytes = f.read()

        data = {
            'image': (io.BytesIO(img_bytes), 'test.jpg'),
            'portion_g': '100' # identifying that user input might be ignored in favor of auto-detect
        }

        # 4. Make Request
        response = self.app.post('/predict', data=data, content_type='multipart/form-data')
        data = response.json
        
        print("Status Code:", response.status_code)
        print("Response Data:", data)

        self.assertEqual(response.status_code, 200)
        
        # 5. Verify Fuzzy Logic
        # Medium (300g) * Average (1.0) = 300g
        self.assertIn('meta', data)
        self.assertEqual(data['meta']['visual_size'], 'Medium')
        self.assertEqual(data['meta']['estimated_weight_g'], 300)
        
        # 6. Verify Nutrition Scaling
        # Base 100g has 250 cal. 300g should have 750 cal.
        self.assertEqual(data['nutrition']['calories'], 750)

if __name__ == '__main__':
    unittest.main()
