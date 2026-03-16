const Navbar = () => {

    return (

        <nav className="w-full bg-gray-900 text-white shadow-lg">

            <div className="max-w-6xl mx-auto px-6 py-4 flex justify-between items-center">

                <h1 className="text-xl font-bold">
                    Skin Lesion AI
                </h1>

                <div className="flex gap-6">

                    <button className="hover:text-blue-400">
                        Home
                    </button>

                    <button className="hover:text-blue-400">
                        Upload
                    </button>

                    <button className="hover:text-blue-400">
                        About
                    </button>

                </div>

            </div>

        </nav>

    )

}

export default Navbar