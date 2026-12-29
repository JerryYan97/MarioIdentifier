
I want to be able to let my friends to try out this model online through a web page. For example, they can upload an image through the web page and know whether it contains Mario.

# The whole software architecture design maybe broken down to these parts:
(1): The web page to upload image and the server that holds this page.
(2): On that server, it also hosts a relay server that get the web page request (E.g. The uploaded Image) and sends it to my local computer that hosts this NN to provide the identification services. I have a digital ocean account to hold a public IP, so I am thinking using a docker to hold the web server as well as the relay server.
(3): My local computer that provides the identification services.
(4): I should be able to test them first by launching them on my local computer (in LAN first).

## The Front End:
The Front end web page should be able to show the service connectivity (1): Whether it can connect to the relay server. (2): If it can connect to the relay server, can the relay server connet to the local computer host.

Besides, the user should be able to upload the image. The front end is responsible for the resizing and encoding and send the data to the relay server.

If the front end cannot connect to the local computer host, then it shouldn't send the image.

## The Relay Server:
The relay server detect local computer host and the end user's requests. Relay relevant info to the host computer and relay the result back. It should be able to print/log the necessary status.

## The Web Server:
Host the front end web page.

## Local Computer Server:
Use a python script as a simple local server. It should be able to print and log the necessary status

# The Questions

(1): Is it ok to use the following tech stack:
Front-End uses HTML+Javascript+CSS
Relay Server and the web server uses GO
The local computer host uses Python?

(2): What should be the API between each components communication?
I assuem we need to design a REST style API?

