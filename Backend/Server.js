const express = require("express")
const multer = require("multer")
const axios = require("axios")
const FormData = require("form-data")
const fs = require("fs")
const cors = require("cors")

const app = express()

app.use(cors())

const upload = multer({ dest: "uploads/" })


app.post("/segment", upload.single("image"), async (req, res) => {

    try {

        const form = new FormData()

        form.append("image", fs.createReadStream(req.file.path))

        const response = await axios.post(
            "http://127.0.0.1:5000/predict",
            form,
            { headers: form.getHeaders() }
        )

        res.json(response.data)

    } catch (error) {

        console.error(error)

        res.status(500).send("Error processing image")

    }

})


app.listen(3001, () => {

    console.log("Node server running on port 3001")

})