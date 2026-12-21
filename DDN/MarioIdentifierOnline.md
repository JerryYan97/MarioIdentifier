
I want to be able to let my friends to try out this model online through a web page. For example, they can upload an image through the web page and know whether it contains Mario.

The whole software architecture design maybe broken down to these parts:
(1): The web page to upload image and the server that holds this page.
(2): On that server, it also hosts a relay server that get the web page request (E.g. The upload Image) and sends it to my local computer that hosts this NN to provide the identification services.
(3): My local computer that provides the identification services.