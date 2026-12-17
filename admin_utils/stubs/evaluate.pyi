class loading:
    class ImportableModule: ...

    @staticmethod
    def evaluation_module_factory(
        path: str, *args: object, **kwargs: object
    ) -> ImportableModule: ...
