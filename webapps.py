import numpy as np

import streamlit as st
import pickle


from streamlit_option_menu import option_menu
diabetes_loaded_model=pickle.load(open('E:/streamlitex/streamlitoption2/dia_trainedmodel.sav','rb'))

breast_loaded_model=pickle.load(open('E:/streamlitex/streamlitoption2/breast_trained_model','rb'))

with st.sidebar:
    selected=option_menu('Multi deasease prediction',['Diabetes prediciton','Breast cancer prediciton'],default_index=0)

if (selected=='Diabetes prediciton'):
    st.title('Diabetes prediciotion')

    col1,col2,col3=st.columns(3)
    with col1:
            Pregnancies=st.number_input('Enter the pregancies',min_value=0)
    with col2:
            Glucose=st.number_input("Enter the Glucose",min_value=0)
    with col3:
            BloodPressure=st.number_input("Enter the Blood pressure",min_value=0)
    with col1:
            SkinThickness=st.number_input("Enter the skinthickness",min_value=0)
    with col2:
            Insulin=st.number_input("Enter the Insulin",min_value=0)
    with col3:
            BMI=st.number_input("Enter the BMi",min_value=0.0,format='%.1f')
    with col1:
            DiabetesPedigreeFunction=st.number_input('Enter the Diabetespedigree function',min_value=0.000,format='%.3f')
    with col2:
            Age=st.number_input("Enter the  Age", min_value=0)

    dia_diagonsis=''

    if st.button('press to predict diabetes prediction'):
         input=[Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age]
         inputasarray=np.asarray(input)
         inputreshape=inputasarray.reshape(1,-1)
         dia_predict=diabetes_loaded_model.predict(inputreshape)

         if dia_predict[0]==1:
           dia_diagonsis='malignant'
         else:
           dia_diagonsis='bening'

         st.success(dia_diagonsis)

      


      



if (selected=='Breast cancer prediciton'):
    st.title('Breast cancer predicton')

    col1,col2,col3=st.columns(3)

    with col1:
          radius_mean=st.number_input('Enter the radius_mean',min_value=0.00,format='%.2f')
          texture_mean=st.number_input('Enter the texture_mean:',min_value=0.00,format='%.2f')
          perimeter_mean=st.number_input("Enter the perimeter_mean",min_value=0.0,format='%.1f')
          area_mean=st.number_input('Enter the area mean:',min_value=0)
          smoothness_mean=st.number_input("Entert the smoothness_mean",min_value=0.0000,format='%.4f')
          compactness_mean=st.number_input("Enter the compactness_mean",min_value=0.0000,format='%.4f')
          concavity_mean=st.number_input("Enter the concavity_mean",min_value=0.0000,format='%.4f')
          concave_points_mean=st.number_input("Enter the concane_point__mean",min_value=0.000,format='%.4f')
          symmetry_mean=st.number_input("Enter the symmentry_mean",min_value=0.0000,format='%.4f')
       
          fractal_dimension_mean=st.number_input("Enter the fractual dimenstion",min_value=0.00000,format='%.5f')
          radius_se=st.number_input('Enter radius_se',min_value=0.000,format='%.3f')
          texture_se=st.number_input("Enter the texture_se",min_value=0.0000,format='%.4f')
          perimeter_se=st.number_input("Enter the perimeter_se",min_value=0.000,format='%.3f')
          area_se=st.number_input('Enter the are_se',min_value=0.0,format='%.1f')
          smoothness_se=st.number_input('Enter the smoothness',min_value=0.000000,format='%.6f')
          compactness_se=st.number_input('Enter the compactness_se',min_value=0.00000,format='%.5f')
          concavity_se=st.number_input('Enter the concavity_se',min_value=0.00000,format='%.5f')
          concave_points_se=st.number_input('Enter the concave_points_se',min_value=0.00000,format='%.5f')
          symmetry_se=st.number_input('Enter the symmetry_se',min_value=0.00000,format='%.5f')
          fractal_dimension_se=st.number_input('Enter the fractual_dimension',min_value=0.000000,format='%.6f')
          radius_worst=st.number_input('Enter the radius_worst',min_value=0.00,format='%.2f')
          texture_worst=st.number_input('Enter the texture_worst',min_value=0.00,format='%.2f')
          perimeter_worst=st.number_input('Enter the perimeter_worst',min_value=0.0,format='%.1f')
          area_worst=st.number_input('Enter the area worst',min_value=0)
          smoothness_worst=st.number_input("Enter the smoothness_worst",min_value=0.0000,format='%.4f')
          compactness_worst=st.number_input("Enter thecompactness_worst ",min_value=0.0000,format='%.4f')
          concavity_worst=st.number_input("Enter the cancavity_worst",min_value=0.0000,format='%.4f')
          concave_points_worst=st.number_input("Enter the cancae_point_worst",min_value=0.0000,format='%.4f')
          symmetry_worst=st.number_input("Enter the symmetryz_worst",min_value=0.0000,format='%.4f')
          fractal_dimension_worst=st.number_input("Enter the fractual_dimentsion",min_value=0.0000,format='%.4f')
    prediction=''
    if st.button("ready to prediction"):
      
      input=([radius_mean,texture_mean,perimeter_mean,area_mean,smoothness_mean,compactness_mean,concavity_mean,concave_points_mean,symmetry_mean,fractal_dimension_mean,radius_se,texture_se,perimeter_se,area_se,smoothness_se,compactness_se,concavity_se,concave_points_se,symmetry_se,fractal_dimension_se,radius_worst,texture_worst,perimeter_worst,area_worst,smoothness_worst,compactness_worst,concavity_worst,concave_points_worst,symmetry_worst,fractal_dimension_worst])
      inputasarray=np.asarray(input)

      inputreshape=inputasarray.reshape(1,-1)

      prediction=breast_loaded_model.predict(inputreshape)


      if prediction[0]==0:
        prediction='bening'

      else:
         prediction='malignant'

      st.success(prediction)