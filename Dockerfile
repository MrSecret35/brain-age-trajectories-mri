FROM gitlab.di.unito.it:5000/eidoslab/eidos-images/eidos-base-pytorch:2.2.1

RUN pip3 install tensorboard
RUN pip3 install nilearn
RUN pip3 install nibabel
RUN pip3 install scikit-image

RUN pip3 install --upgrade https://github.com/EIDOSLAB/torch-segmentation-3d/tarball/f798a0add5f3b9b63d0b6cafd8e2546e6a56c996

# Copy source files and make it owned by the group eidoslab
# and give write permission to the group
COPY src /src
RUN chmod 775 /src
RUN chown -R :1337 /src

WORKDIR /src

ENTRYPOINT ["python3"]
