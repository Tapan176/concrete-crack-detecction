from flask import Flask, Response, render_template
import cv2

app = Flask(__name__)

# Create a VideoCapture object to read from the webcam
cap = cv2.VideoCapture(0)

def gen_frames():
    while True:
        # Read a frame from the webcam
        success, frame = cap.read()
        if not success:
            break

        # TODO: Implement your image processing algorithm here

        # Example: Invert the colors of the frame
        frame = cv2.bitwise_not(frame)

        # Convert the frame to JPEG format for streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        # Yield the JPEG frame as a Flask response
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    # Render the HTML template with the JavaScript code
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    # Return a Flask response with the video stream
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)

# from flask import Flask, render_template, Response
# import cv2

# app = Flask(__name__)

# # Open the first camera connected to the computer
# cap = cv2.VideoCapture(0)

# def generate_frames():
#     while True:
#         # Capture frame-by-frame
#         ret, frame = cap.read()

#         if not ret:
#             break

#         # Convert the frame to JPEG format
#         ret, buffer = cv2.imencode('.jpg', frame)
#         frame = buffer.tobytes()

#         # Yield the JPEG frame as a Flask response
#         yield (b'--frame\r\n'
#                b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# @app.route('/')
# def index():
#     # Render the HTML template that displays the video feed
#     return render_template('index.html')

# @app.route('/video_feed')
# def video_feed():
#     # Return a Flask response with the video stream
#     return Response(generate_frames(),
#                     mimetype='multipart/x-mixed-replace; boundary=frame')

# if __name__ == '__main__':
#     app.run(debug=True)
