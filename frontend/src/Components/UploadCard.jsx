import { useState } from "react"

const UploadCard = () => {

    const [image, setImage] = useState(null)
    const [preview, setPreview] = useState(null)
    const [loading, setLoading] = useState(false)
    const [result, setResult] = useState(null)

    const handleImage = (e) => {

        const file = e.target.files[0]

        setImage(file)

        setPreview(URL.createObjectURL(file))
    }

    const sendImage = async () => {

        if (!image) return

        const formData = new FormData()

        formData.append("image", image)

        setLoading(true)

        try {

            const res = await fetch(
                "http://localhost:3001/segment",
                {
                    method: "POST",
                    body: formData
                }
            )

            if (!res.ok) {
                const errText = await res.text()
                console.error("Server Error:", errText)
                alert(`Error from server: ${res.status} - ${errText}`)
                setLoading(false)
                return
            }

            const data = await res.json()

            if (data.prediction && Array.isArray(data.prediction)) {
                console.error("Received raw array instead of Base64.", data.prediction)
                alert("The API returned an array! You need to STOP and RESTART your Python app.py server to apply the latest changes to model_loader.py.")
                setResult(null)
                setLoading(false)
                return
            }

            setResult(data.prediction)

        }
        catch (err) {

            console.error("Network Error:", err)
            alert("Network connection error: " + err.message)

        }

        setLoading(false)
    }

    return (

        <div className="max-w-xl mx-auto bg-white shadow-lg rounded-xl p-6 text-center">

            <input type="file" onChange={handleImage} />

            <button
                onClick={sendImage}
                className="bg-blue-600 text-white px-6 py-2 rounded mt-4 hover:bg-blue-700"
            >
                Run AI Prediction
            </button>

            {preview && (

                <div className="mt-6">

                    <h3 className="font-semibold">Uploaded Image</h3>

                    <img
                        src={preview}
                        className="mx-auto mt-3 w-64 rounded"
                    />

                </div>

            )}

            {loading && (

                <p className="mt-4 text-blue-500">
                    Running AI Model...
                </p>

            )}

            {result && (

                <div className="mt-6">

                    <h3 className="font-semibold text-green-600">Segmentation Mask</h3>

                    <img
                        src={`data:image/png;base64,${result}`}
                        className="mx-auto mt-3 w-64 rounded shadow-md"
                        alt="Segmentation Mask"
                    />

                </div>

            )}

        </div>

    )

}

export default UploadCard