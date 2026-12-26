from django.shortcuts import render, redirect
from django.contrib.auth.models import User
from django.contrib import messages
from Users.models import Prediction
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
import pandas as pd

def adminhome(request):
    users = User.objects.filter(is_staff=False, is_superuser=False) 
    return render(request, "Admin/adminhome.html", {"users": users})

def admin_update_userstatus(request, user_id):
    try:
        user = User.objects.get(id=user_id)
        
        # Toggle the is_active status
        user.is_active = not user.is_active
        user.save()

        # Display message based on the action
        if user.is_active:
            messages.success(request, f"User {user.username} has been activated.")
        else:
            messages.success(request, f"User {user.username} has been deactivated.")
        
        return redirect('adminhome')  # Redirect back to the admin home page
    except User.DoesNotExist:
        messages.error(request, "User not found.")
        return redirect('adminhome')
    
def adminuserprediction(request):
    predictions = Prediction.objects.all().order_by('-predicted_at')
    return render(request, 'admin/adminuserprediction.html', {'predictions': predictions})

def admingraphs(request):
    # Get prediction counts by class
    predictions = Prediction.objects.values('predicted_class')
    df = pd.DataFrame(predictions)
    class_counts = df['predicted_class'].value_counts()

    # Generate bar plot
    plt.figure(figsize=(6, 4))
    sns.barplot(x=class_counts.index, y=class_counts.values)
    plt.title('Prediction Counts by Class')
    plt.xlabel('Predicted Class')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()

    # Convert bar plot to base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png')
    buffer.seek(0)
    bar_image_png = buffer.getvalue()
    buffer.close()
    bar_graph = base64.b64encode(bar_image_png).decode('utf-8')

    # Generate pie chart
    plt.figure(figsize=(6, 4))
    plt.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%', startangle=140)
    plt.title('Prediction Distribution by Class')
    plt.tight_layout()

    # Convert pie chart to base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png')
    buffer.seek(0)
    pie_image_png = buffer.getvalue()
    buffer.close()
    pie_graph = base64.b64encode(pie_image_png).decode('utf-8')

    # Pass both graphs to the template
    context = {
        'bar_graph': f'data:image/png;base64,{bar_graph}',
        'pie_graph': f'data:image/png;base64,{pie_graph}'
    }
    return render(request, 'admin/admingraphs.html', context)
