from django.db import models

# Create your models here.
class Prediction(models.Model):
    input_data = models.TextField()
    predicted_class = models.CharField(max_length=100)
    predicted_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.predicted_class} at {self.predicted_at}"